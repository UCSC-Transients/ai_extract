"""Evaluate frozen Stage 1–3 geometry on the diagnostic suite, without opening holdout."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ai_extract.models.spectrum_extraction_vit import SpectrumExtractionViT
from ai_extract.models.trace_param_vit import TraceParamViT
from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.training.checkpoints import load_checkpoint
from ai_extract.training.stage1_trainer import CenterSupervisedDataset,prepare_inputs
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.apall_trace import find_trace_spine_pair_stable_detail
from ai_extract.training.truth_geometry import truth_geometry_from_row,legendre_spine_y
from ai_extract.training.provenance import dataset_identity,sha256_file
from ai_extract.tools.diagnose_extraction import json_safe


def link_gallery(output: Path) -> None:
    """Include geometry results in an existing extraction gallery, once."""
    gallery = output / 'index.html'
    if not gallery.exists():
        return
    content = gallery.read_text()
    if 'id="geometry-diagnostics"' in content:
        return
    section = '''<section id="geometry-diagnostics"><h2>Stages 1–3 geometry</h2>
<p><a href="geometry_metrics.csv">Per-object geometry metrics</a> ·
<a href="geometry_summary.json">Geometry summary and provenance</a></p>
<a href="geometry_summary.png"><img src="geometry_summary.png" alt="Geometry errors across the diagnostic suite"></a></section>'''
    gallery.write_text(content.replace('<h2>isolated</h2>', section + '<h2>isolated</h2>'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    for stage in (1,2,3):p.add_argument(f'--stage{stage}',required=True)
    args=p.parse_args();torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=True)
    models=[SpectrumExtractionViT(),TraceParamViT(),Stage3SpectrumViT()]
    for i,model in enumerate(models,1):load_checkpoint(model,getattr(args,f'stage{i}'));model.eval()
    ds=CenterSupervisedDataset(str(args.root/'input_params.csv'),str(args.root),labels_csv=str(args.root/'spectra/labels.csv'))
    labels=pd.read_csv(args.root/'spectra/labels.csv');records=[]
    with torch.no_grad():
        for pos in range(len(ds)):
            row=labels.iloc[ds.valid_indices[pos]]
            if row['split']!='validation':continue
            blue,red,_=ds[pos];inputs=prepare_inputs(blue[None],red[None],False)
            one=models[0](inputs);two=models[1](inputs);three=models[2](inputs)
            geom=truth_geometry_from_row(row,1200);truth=np.r_[geom.spine_blue(1200),geom.spine_red(1200)]
            cb,cr,tb,tr=three[:4]
            direct=np.r_[legendre_spine_y(float(cb[0]),tuple(tb[0].tolist()),1200),legendre_spine_y(float(cr[0]),tuple(tr[0].tolist()),1200)]
            record=dict(object=Path(row.blue_image).stem[:-1],scenario=row.diagnostic_scenario,
                true_center=float(row.center_y),stage1_center=float(one.center_pred[0]),
                stage1_center_error=max(abs(float(one.center_blue[0])-geom.center_blue),abs(float(one.center_red[0])-geom.center_red)),
                classical_center=float(one.center_classical[0]),classical_center_error=abs(float(one.center_classical[0])-float(row.center_y)),
                stage3_trace_p90=float(np.percentile(np.abs(direct-truth),90)))
            pb,pr=models[1].decode_params_batch(two)
            bimg=arm_science_channel(blue.numpy(),'blue');rimg=arm_science_channel(red.numpy(),'red')
            for name,center in (('stage2_oracle',float(row.center_y)),('stage2_learned_center',float(one.center_pred[0]))):
                try:
                    b,r,st=find_trace_spine_pair_stable_detail(bimg,rimg,center,trace_params_blue=pb[0],trace_params_red=pr[0],verbose=False)
                    record[name+'_stable']=st.valid
                    record[name+'_reason']=st.reason
                    record[name+'_p90']=float(np.percentile(np.abs(np.r_[b.y_spine,r.y_spine]-truth),90)) if st.valid else float('inf')
                except Exception as exc:
                    record[name+'_stable']=False;record[name+'_reason']=str(exc);record[name+'_p90']=float('inf')
            records.append(record)
            print(f'geometry {len(records)}/{len(ds)}',flush=True)
    frame=pd.DataFrame(records);frame.to_csv(args.output/'geometry_metrics.csv',index=False)
    summary={}
    names=['stage1_center_error','classical_center_error','stage2_oracle_p90','stage2_learned_center_p90','stage3_trace_p90']
    for name in names:
        vals=frame[name].to_numpy()
        summary[name]=dict(n=len(vals),nonfinite=int((~np.isfinite(vals)).sum()),
            median=float(np.quantile(vals,.5,method='nearest')),p90=float(np.quantile(vals,.9,method='nearest')),above_1px=int((vals>1).sum()))
    summary['provenance']=dict(dataset_id=dataset_identity(args.root),holdout_opened=False,
        checkpoint_sha256={f'stage{i}':sha256_file(Path(getattr(args,f'stage{i}'))) for i in (1,2,3)})
    (args.output/'geometry_summary.json').write_text(json.dumps(json_safe(summary),indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    axes[0,0].scatter(frame.true_center,frame.stage1_center,label='Stage 1 learned',s=18)
    axes[0,0].scatter(frame.true_center,frame.classical_center,label='Classical baseline',s=18)
    axes[0,0].plot([60,100],[60,100],color='black',ls='--');axes[0,0].set(xlabel='True center (pixel)',ylabel='Predicted center (pixel)',title='Center identification across the full suite');axes[0,0].legend()
    for name in names:
        vals=np.sort(frame[name].to_numpy());good=np.isfinite(vals)
        axes[0,1].plot(vals[good],np.arange(1,len(vals)+1)[good]/len(vals),label=name.replace('_',' '))
    axes[0,1].set(xlabel='Absolute center error or per-object trace p90 (pixel)',ylabel='Fraction of all 72 objects',title='Errors; unstable cases retained in the denominator',xscale='symlog',xlim=(0,40),ylim=(0,1));axes[0,1].legend(fontsize=7)
    for name in names[2:]:
        vals=frame[name].to_numpy();good=np.isfinite(vals)
        axes[1,0].scatter(np.arange(len(vals))[good],vals[good],label=name.replace('_',' '),s=16,alpha=.7)
    axes[1,0].set(xlabel='Object index (12 per scenario)',ylabel='Trace p90 residual (pixel)',title='Trace errors by object',yscale='symlog');axes[1,0].legend(fontsize=7)
    scenarios=list(frame.scenario.unique());x=np.arange(len(scenarios))
    for j,name in enumerate(names[2:]):
        counts=[100*float((frame.loc[frame.scenario==s,name]<.3).mean()) for s in scenarios]
        axes[1,1].bar(x+(j-1)*.25,counts,width=.25,label=name.replace('_',' '))
    axes[1,1].set(xticks=x,xticklabels=scenarios,ylabel='Objects with trace p90 < 0.3 pixel (%)',title='Tracing success by scenario',ylim=(0,105));axes[1,1].tick_params(axis='x',rotation=25);axes[1,1].legend(fontsize=7)
    fig.suptitle('Stages 1–3 · 72 fresh synthetic objects · frozen one-epoch checkpoints',fontsize=14)
    fig.savefig(args.output/'geometry_summary.png',dpi=140);plt.close(fig)
    link_gallery(args.output)
    print(json.dumps(json_safe(summary),indent=2),flush=True)

if __name__=='__main__':main()
