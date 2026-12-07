"""Expanded synthetic Stage 4/5 diagnostics using the actual extraction path.

Frozen smoke checkpoints, oracle trace/seeing/context, validation templates only.
This is a stress test, not a release benchmark or a human-reference comparison.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import html
import json
from pathlib import Path
import tempfile
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np
import pandas as pd
from astropy.io import fits
import torch

from ai_extract.extraction import extract_selected
from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.synthetic.generate import generate_observation_pair, PIXEL_SCALE
from ai_extract.training.checkpoints import load_checkpoint
from ai_extract.training.provenance import seal_dataset, dataset_identity, sha256_file
from ai_extract.training.stage1_trainer import CenterSupervisedDataset, prepare_inputs
from ai_extract.training.stage5_extraction import trace_params_to_apall_stage5
from ai_extract.training.truth_geometry import truth_geometry_from_row
from ai_extract.utils.apall_wrapper import run_apall
from ai_extract.utils.simple_apall import fit_background
from ai_extract.validation.science_metrics import relative_flux_error, host_contamination

SCENARIOS = ('isolated', 'offset_host', 'faint_on_host', 'nuclear', 'tilted_sky', 'masked_cosmics')
BIN_PIXELS = 50  # Fixed before evaluation; 24 bins per arm, no rejected sky/edge bins.


def json_safe(value):
    if isinstance(value, dict): return {k: json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def generate_suite(root: Path, *, seed: int, replicates: int) -> None:
    """Generate a balanced challenge suite; never train on it or open held-out templates."""
    if root.exists() and any(root.iterdir()): raise FileExistsError(root)
    pkg = Path(__file__).resolve().parents[1]
    sn = sorted((pkg/'sn_input').glob('*'))[0]
    gal = sorted((pkg/'gal_input').glob('*'))[0]
    sky = pkg/'licksky.txt'
    rng = np.random.default_rng(seed)
    rows = []
    for scenario in SCENARIOS:
        for rep in range(replicates):
            center = float(rng.uniform(66, 94))
            sign = -1 if rep%2 else 1
            ratio = {'isolated':1., 'offset_host':.2, 'faint_on_host':.02,
                     'nuclear':.01, 'tilted_sky':.2, 'masked_cosmics':.2}[scenario]
            separation = {'isolated':25.,'offset_host':20.,'faint_on_host':5.,
                          'nuclear':0.,'tilted_sky':12.,'masked_cosmics':12.}[scenario]
            params = dict(sn_pos=center, gal_pos=center+sign*separation,
                sn_scale=(800.,5000.,15000.)[rep%3], snr=1., sn_gal_ratio=ratio,
                sky_ratio=100. if scenario=='tilted_sky' else (1.,5.)[rep%2],
                gal_width=(6.,12.)[(rep//3)%2], seeing=(1.5,2.2,3.2)[(rep//2)%3],
                include_galaxy=scenario!='isolated', y_size=160, x_size=1200,
                sky_mode='tilt', sky_tilt_span_px=3. if scenario=='tilted_sky' else .5,
                scenario=scenario, blue_sens=str(pkg/'blue_sens.txt'), red_sens=str(pkg/'red_sens.txt'),
                blue_wstart=3500., blue_wend=5550., red_wstart=5500., red_wend=9400.)
            def trace():
                return dict(trace_a=0.,trace_b=float(rng.uniform(-2.5,2.5)),
                            trace_c=float(rng.uniform(-2.5,2.5)),trace_d=float(rng.uniform(-2.,2.)))
            pair = generate_observation_pair(index=len(rows)+1,sn_path=str(sn),gal_path=str(gal),
                sky_path=str(sky),output_dir=str(root),params=params,trace_blue=trace(),trace_red=trace(),rng=rng)
            row=pair.row; row.update(split='validation',diagnostic_scenario=scenario,replicate=rep)
            if scenario=='masked_cosmics':
                geom=truth_geometry_from_row(row,1200)
                for arm,spine in (('blue',geom.spine_blue(1200)),('red',geom.spine_red(1200))):
                    with fits.open(root/row[f'{arm}_image'],mode='update') as hdus:
                        # Include target pixels and background bands, with no complete lost columns.
                        xs=rng.choice(1200,80,replace=False)
                        offsets=rng.choice([-18,-12,-1,0,1,12,18],len(xs))
                        ys=np.rint(spine[xs]+offsets).astype(int)
                        hdus[0].data[ys,xs]+=50000.
                        hdus['MASK'].data[ys,xs]=1
            rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(root/'spectra/labels.csv',index=False)
    frame[['blue_image','red_image','center_y','seeing_arcsec']].to_csv(root/'input_params.csv',index=False)
    seal_dataset(root,seed=seed,templates=[str(p) for p in (sn,gal,sky,pkg/'blue_sens.txt',pkg/'red_sens.txt')])


def settings_for_models(root: Path, checkpoints: dict[str, str]) -> list[dict]:
    """Read each image once for inference; retain checkpoint oracle context explicitly."""
    ds=CenterSupervisedDataset(str(root/'input_params.csv'),str(root),labels_csv=str(root/'spectra/labels.csv'))
    rows=pd.read_csv(root/'spectra/labels.csv')
    models={}
    for stage,path in checkpoints.items():
        model=Stage3SpectrumViT(); payload=load_checkpoint(model,path)
        if not payload['mode'].startswith('oracle'): raise ValueError('Expected an explicitly oracle checkpoint')
        model.eval();models[stage]=(model,payload)
    jobs=[]
    with torch.no_grad():
        for pos in range(len(ds)):
            index=ds.valid_indices[pos];row=rows.iloc[index].to_dict()
            if row['split']!='validation': continue
            blue,red,_=ds[pos];inputs=prepare_inputs(blue[None],red[None],False)
            ctx=Stage3SpectrumViT.context_from_row(row,torch.device('cpu'))
            settings={}
            for stage,(model,payload) in models.items():
                cfg=payload['config'];width=float(cfg.get('fixed_width_px',cfg.get('bsample_width_px',1.)))
                bands=model.forward_bsample_fixed_width(inputs,width,context=ctx)[0].tolist()
                if stage=='stage4': low=high=width/2
                else:
                    al,ah=model.forward_aperture_fixed_bsample(inputs,width,context=ctx)
                    low,high=float(al[0]),float(ah[0])
                settings[stage]=dict(low=low,high=high,bands=bands)
            settings['fixed_baseline']=dict(low=6.,high=6.,bands=[-25.,-15.,15.,25.])
            jobs.append(dict(root=str(root),row=row,settings=settings))
    return jobs


def evaluate_arm(root: Path,row: dict,arm: str,setting: dict) -> dict:
    """Actual run_apall result, with independent component/error-budget diagnostics."""
    path=root/row[f'{arm}_image']
    with fits.open(path) as hdus:
        image=hdus[0].data.astype(float);var=hdus['VARIANCE'].data.astype(float);bad=hdus['MASK'].data.astype(bool)
    ny,nx=image.shape;geom=truth_geometry_from_row(row,nx)
    params=trace_params_to_apall_stage5(getattr(geom,f'tp_{arm}'),center_px=getattr(geom,f'center_{arm}'),
        ap_low_px=setting['low'],ap_high_px=setting['high'],b_sample=setting['bands'],nx=nx,
        legendre_bcd=getattr(geom,f'legendre_{arm}'),seeing_fwhm_pix=float(row['seeing_arcsec'])/PIXEL_SCALE)
    details={}
    with tempfile.TemporaryDirectory() as tmp:
        flux,err,_=run_apall(str(path),params,str(Path(tmp)/'spectrum.txt'),variance=var,bad_mask=bad,diagnostics=details)
    truth_file=root/row[f'{arm}_truth'];wave,truth=np.loadtxt(truth_file,unpack=True)
    components={kind:fits.getdata(truth_file.with_name(truth_file.stem+f'_{kind}.fits')).astype(float)
                for kind in ('source','host','sky')}
    result=extract_selected(image,var,trace=details['trace'],target_id=path.stem,
        background=details['background'],bad_mask=bad,profile=details['profile'],
        ap_low=setting['low'],ap_high=setting['high'])
    np.testing.assert_allclose(flux,result.flux,rtol=1e-6,atol=1e-6,equal_nan=True)
    np.testing.assert_allclose(err**2,result.variance,rtol=1e-6,atol=1e-6,equal_nan=True)
    weights=result.weights
    true_bg=components['host']+components['sky']
    control=extract_selected(image,var,trace=details['trace'],target_id=path.stem,
        background=true_bg,bad_mask=bad,profile=details['profile'],ap_low=setting['low'],ap_high=setting['high'])
    # Counterfactual host contribution: identical noise, weights, target and sky;
    # remove known host and refit the empirical background. No inference forward model.
    no_host=np.where(bad,np.nan,image-components['host'])
    bg_no_host=fit_background(no_host,details['trace'],params)
    host_res=(weights*(components['host']-(details['background']-bg_no_host))).sum(axis=0)
    bg_error=(weights*(true_bg-details['background'])).sum(axis=0)
    source=(weights*components['source']).sum(axis=0)
    noise=(weights*np.where(bad,0.,image-components['source']-true_bg)).sum(axis=0)
    valid=np.isfinite(flux)
    np.testing.assert_allclose(flux[valid]-truth[valid],(bg_error+source-truth+noise)[valid],rtol=1e-6,atol=1e-5)
    return dict(wave=wave,truth=truth,flux=flux,error=err,control=control.flux,control_error=np.sqrt(control.variance),
        host_residual=host_res,bg_error=bg_error,source_error=source-truth,noise=noise,
        image=image,background=details['background'],true_bg=true_bg,trace=details['trace'],
        bands=params['b_sample'],low=setting['low'],high=setting['high'],valid=valid,bad=bad)


def binned(array: np.ndarray) -> np.ndarray:
    return np.add.reduceat(array,np.arange(0,len(array),BIN_PIXELS))/BIN_PIXELS


def metrics_for_pair(arms: dict) -> dict:
    join=lambda name:np.concatenate([arms[a][name] for a in ('blue','red')])
    flux,truth=join('flux'),join('truth')
    relative=relative_flux_error(flux,truth,bin_pixels=BIN_PIXELS)
    native=relative_flux_error(flux,truth,bin_pixels=1)
    control=relative_flux_error(join('control'),truth,bin_pixels=BIN_PIXELS)
    valid=np.isfinite(flux)&np.isfinite(join('error'))&(join('error')>0)
    pull=(flux[valid]-truth[valid])/join('error')[valid]
    cp=(join('control')-truth)/join('control_error')
    return dict(success=bool(valid.all()),numerically_valid=bool(valid.all()),invalid_pixels=int((~valid).sum()),
        relative_pass=relative['pass'],relative_max=relative.get('max_relative_error'),
        native_relative_pass=native['pass'],native_relative_max=native.get('max_relative_error'),
        native_global_scale=native.get('global_scale'),
        relative_available=relative['available'],relative_reason=relative.get('reason'),
        global_scale=relative.get('global_scale'),control_relative_max=control.get('max_relative_error'),
        control_relative_pass=control['pass'],host_contamination=host_contamination(join('host_residual'),truth),
        background_error_fraction=float(np.sum(np.abs(join('bg_error')))/np.sum(np.abs(truth))),
        source_error_fraction=float(np.sum(np.abs(join('source_error')))/np.sum(np.abs(truth))),
        pull_rms=float(np.sqrt(np.mean(pull**2))) if pull.size else float('nan'),
        control_pull_rms=float(np.sqrt(np.nanmean(cp**2))),
        conditional_1sigma_coverage=float(np.mean(np.abs(pull)<1)) if pull.size else float('nan'))


def plot_object(out: Path,tag: str,scenario: str,stage: str,arms: dict,metrics: dict) -> None:
    fig,axes=plt.subplots(7,2,figsize=(16,22),layout='constrained')
    for col,arm in enumerate(('blue','red')):
        d=arms[arm];x=np.arange(len(d['wave']));wave=d['wave'];center=float(np.mean(d['trace']))
        y0=max(0,int(center)-32);y1=min(d['image'].shape[0],int(center)+33)
        for row,cut,title in ((0,d['image'],'INPUT: target + galaxy + sky + noise'),
                              (1,d['image']-d['background'],'INPUT minus FITTED background (galaxy residual remains)')):
            shown=np.where(d['bad'],np.nan,cut)
            v0,v1=np.nanpercentile(shown,[1,99.5]);width=max((v1-v0)/100,1e-6)
            ax=axes[row,col]
            im=ax.imshow(cut,origin='lower',aspect='auto',extent=[0,len(x),-.5,cut.shape[0]-.5],
                norm=AsinhNorm(linear_width=width,vmin=v0,vmax=v1),cmap='gray')
            ax.plot(x,d['trace'],color='cyan',lw=.8,label='True trace (oracle)')
            for edge in (-d['low'],d['high']):ax.plot(x,d['trace']+edge,color='orange',lw=.6)
            for edge in d['bands']:ax.plot(x,d['trace']+edge,color='magenta',lw=.6,ls='--')
            ax.set(title=f'{arm}: {title}',xlabel='Dispersion pixel',ylabel='Spatial pixel')
            ax.legend(fontsize=7);fig.colorbar(im,ax=ax,label='electrons; per-panel asinh stretch',pad=.01)
        ax=axes[2,col];mid=len(x)//2;ys=np.arange(d['image'].shape[0]);sl=slice(mid-10,mid+10)
        for name,label,color in [('image','Observed','0.5'),('true_bg','True host + sky','black'),('background','Fitted background','#d95f02')]:
            ax.plot(ys,np.mean(d[name][:,sl],axis=1),label=label,color=color)
        ax.set(xlim=(y0,y1),xlabel='Spatial pixel',ylabel='Electrons / pixel',title='Central 20-column mean profile');ax.legend(fontsize=8)
        ax=axes[3,col];bw=binned(wave)
        for name,label,color in [('truth','Independent target truth','black'),('flux',stage,'#d95f02'),('control','True-background control','#1b9e77')]:
            ax.plot(wave,d[name],label=label,color=color,lw=.6,alpha=.85)
        ax.fill_between(wave,d['flux']-d['error'],d['flux']+d['error'],color='#d95f02',alpha=.18)
        ax.set(xlabel='Synthetic wavelength (Å)',ylabel='Electrons / dispersion pixel',title=f'All {len(x)} native pixels; shading is conditional 1σ');ax.legend(fontsize=8)
        ax=axes[4,col];scale=metrics.get('global_scale')
        if scale and np.isfinite(scale) and scale>0:
            native_scale=metrics.get('native_global_scale')
            if native_scale and np.isfinite(native_scale) and native_scale>0:
                ax.plot(wave,100*(d['flux']/native_scale/d['truth']-1),color='0.6',lw=.5,label='Native pixels')
            ax.plot(bw,100*(binned(d['flux'])/scale/binned(d['truth'])-1),color='#d95f02',lw=1.5,marker='.',label=f'{BIN_PIXELS}-pixel means')
            ax.legend(fontsize=8)
        else:ax.text(.02,.5,'FAIL: no valid positive global normalization',transform=ax.transAxes)
        ax.axhspan(-5,5,color='0.85');ax.axhline(0,color='black',lw=.5)
        ax.set(xlabel='Synthetic wavelength (Å)',ylabel='Relative residual (%)',title='Each resolution: one global scale across both arms; all wavelengths')
        ax=axes[5,col]
        for name,label,color in [('bg_error','Total background error','#d95f02'),('host_residual','Host counterfactual','#7570b3'),('noise','Detector noise','0.5')]:
            ax.plot(bw,100*binned(d[name])/binned(d['truth']),label=label,color=color,lw=1)
        ax.axhline(0,color='black',lw=.5);ax.set(xlabel='Synthetic wavelength (Å)',ylabel='Contribution / target (%)',title='Error attribution at fixed extraction weights');ax.legend(fontsize=8)
        ax=axes[6,col];pull=(d['flux']-d['truth'])/d['error'];cp=(d['control']-d['truth'])/d['control_error']
        finite=pull[np.isfinite(pull)];finite_c=cp[np.isfinite(cp)]
        if len(finite):ax.hist(finite,bins=50,density=True,histtype='step',label=f'{stage}: RMS {np.sqrt(np.mean(finite**2)):.1f}',color='#d95f02')
        if len(finite_c):ax.hist(finite_c,bins=40,density=True,histtype='step',label=f'Control: RMS {np.sqrt(np.mean(finite_c**2)):.2f}',color='#1b9e77')
        ax.set(xlabel='(Extracted − truth) / conditional σ',ylabel='Probability density',title='Background-fit uncertainty is not included');ax.legend(fontsize=8)
    rel=metrics.get('relative_max');host=metrics.get('host_contamination');native=metrics.get('native_relative_max')
    percent=lambda value:f'{100*value:.2f}%' if value is not None and np.isfinite(value) else 'unavailable (FAIL)'
    mode = 'fixed bands/aperture' if stage=='fixed_baseline' else 'one-epoch checkpoint'
    fig.suptitle(f'{tag} · {scenario} · {stage} · ORACLE geometry/context · {mode}\n'
                 f'50-pixel check: {"PASS" if metrics["relative_pass"] else "FAIL"} (max {percent(rel)}); '
                 f'native-pixel check: {"PASS" if metrics["native_relative_pass"] else "FAIL"} (max {percent(native)}); host: {percent(host)}\n'
                 f'Numerically finite: {metrics["success"]} — this is NOT a science pass; orange = aperture, magenta = background bands',fontsize=12)
    fig.savefig(out/f'{tag}_{stage}.png',dpi=110);plt.close(fig)


def evaluate_job(job: dict) -> list[dict]:
    torch.set_num_threads(1)
    root=Path(job['root']);out=Path(job['output']);row=job['row'];tag=Path(row['blue_image']).stem[:-1]
    records=[]
    for stage,setting in job['settings'].items():
        record=dict(object=tag,scenario=row['diagnostic_scenario'],stage=stage,
                    sn_gal_ratio=row['sn_gal_ratio'],seeing=row['seeing_arcsec'],sn_scale=row['sn_scale'],**setting)
        try:
            arms={arm:evaluate_arm(root,row,arm,setting) for arm in ('blue','red')}
            record.update(metrics_for_pair(arms))
            arrays={f'{arm}_{key}':d[key] for arm,d in arms.items() for key in
                ('wave','truth','flux','error','control','control_error','host_residual','bg_error','source_error','noise','trace','valid')}
            np.savez_compressed(out/f'{tag}_{stage}.npz',**arrays)
            plot_object(out,tag,row['diagnostic_scenario'],stage,arms,record)
        except Exception as exc:
            record.update(success=False,relative_pass=False,host_contamination=float('inf'),error=str(exc),traceback=traceback.format_exc())
        records.append(record)
    return records


def render_summary(records: list[dict],out: Path) -> dict:
    frame=pd.DataFrame(records);frame.to_csv(out/'metrics.csv',index=False)
    summary={}
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    colors={'stage4':'#d95f02','stage5':'#1b9e77','fixed_baseline':'#7570b3'}
    for stage in ('stage4','stage5','fixed_baseline'):
        subset=frame[frame.stage==stage];n=len(subset)
        host=pd.to_numeric(subset.get('host_contamination'),errors='coerce')
        summary[stage]=dict(n=n,finite_extractions=int(subset.success.sum()),
            numerical_failures=int((~subset.success).sum()),relative_passes=int(subset.relative_pass.sum()),
            relative_failures=int((~subset.relative_pass).sum()),bin_pixels=BIN_PIXELS,
            native_relative_passes=int(subset.native_relative_pass.sum()),
            native_relative_failures=int((~subset.native_relative_pass).sum()),
            all_objects_pass_50pixel_check=bool(subset.relative_pass.all()),
            contaminated_or_failed=int(((host>.05)|~subset.success|~np.isfinite(host)).sum()))
        for metric,ax in [('relative_max',axes[0,0]),('host_contamination',axes[0,1])]:
            if metric in subset:
                vals=pd.to_numeric(subset[metric],errors='coerce').to_numpy();finite=np.isfinite(vals)
                ax.scatter(np.arange(n)[finite],100*vals[finite],s=20,label=stage,color=colors[stage],alpha=.7)
                ax.set_yscale('symlog',linthresh=.1);ax.axhline(5,color='black',ls='--',lw=.8)
        if 'pull_rms' in subset:
            axes[1,0].scatter(subset.control_pull_rms,subset.pull_rms,label=stage,color=colors[stage],s=20,alpha=.7)
        rates=[]
        for scenario in SCENARIOS:
            group=subset[subset.scenario==scenario];rates.append(float(group.relative_pass.mean())*100)
        offset={'stage4':-.25,'stage5':0.,'fixed_baseline':.25}[stage]
        axes[1,1].bar(np.arange(len(SCENARIOS))+offset,rates,width=.25,label=stage,color=colors[stage])
    axes[0,0].set(title='Full-range relative error after one global normalization',xlabel='Object index (grouped by scenario)',ylabel='Worst 50-pixel-bin error (%)')
    axes[0,1].set(title='Counterfactual residual host / true target',xlabel='Object index (grouped by scenario)',ylabel='Integrated absolute fraction (%)')
    axes[1,0].set(title='Conditional uncertainty: control versus fitted background',xlabel='True-background pull RMS (ideal ≈ 1)',ylabel='Fitted-background pull RMS');axes[1,0].set_yscale('symlog',linthresh=2)
    axes[1,1].set(title=f'{BIN_PIXELS}-pixel check ONLY; not native-pixel accuracy',ylabel='Objects below 5% in every 50-pixel bin (%)',xticks=np.arange(len(SCENARIOS)),xticklabels=SCENARIOS,ylim=(0,105));axes[1,1].tick_params(axis='x',rotation=25)
    for ax in axes.flat:ax.legend(fontsize=8);ax.grid(alpha=.15)
    counts=' | '.join(f'{stage}: 50-pixel {s["relative_passes"]}/{s["n"]}, native {s["native_relative_passes"]}/{s["n"]}' for stage,s in summary.items())
    fig.suptitle('SCIENCE REQUIREMENTS NOT DEMONSTRATED · finite output is not a pass\n'
                 'Objects below 5%: '+counts+'\nFrozen one-epoch checkpoints; oracle geometry/context',fontsize=11)
    fig.savefig(out/'summary.png',dpi=140);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(json_safe(summary),indent=2)+'\n')
    sections=[]
    for scenario in SCENARIOS:
        links=[]
        for row in records:
            if row['scenario']!=scenario:continue
            filename=f'{row["object"]}_{row["stage"]}.png'
            if (out/filename).exists():links.append(f'<a href="{filename}"><img loading="lazy" src="{filename}"><span>{row["object"]} · {row["stage"]}<br>50-pixel check: {"PASS" if row["relative_pass"] else "FAIL"}<br>Native-pixel check: {"PASS" if row["native_relative_pass"] else "FAIL"}<br>Numerically finite only: {row["success"]}</span></a>')
            else:links.append(f'<p>{html.escape(row["object"]+" "+row["stage"]+": "+row.get("error","failure"))}</p>')
        sections.append(f'<h2>{scenario}</h2><div class="grid">'+''.join(links)+'</div>')
    (out/'index.html').write_text('''<!doctype html><html><meta charset="utf-8"><title>Extraction diagnostics</title>
<style>body{font:16px system-ui;margin:30px;max-width:1400px}img{max-width:100%}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:18px}a{color:#174a70}span{display:block;font-size:13px}p{max-width:1000px}</style>
<h1>Stage 4/5 extraction diagnostics</h1><p>New synthetic objects; frozen one-epoch weights plus fixed bands/aperture baseline; true trace, seeing, and scenario context. This checks extraction behavior, not deployment or model superiority. No holdout templates were opened. The two templates are from the existing validation pool.</p>
<p><strong>SCIENCE REQUIREMENTS NOT DEMONSTRATED. Finite output does not mean an accurate spectrum.</strong> The 50-pixel result is a coarse diagnostic chosen for this run, not an agreed final release criterion. Native-pixel results are reported separately; noise can cause failures without implying calibration bias. Each resolution uses one fitted scalar across both arms.</p>
<p>The first image is the actual input, including galaxy and sky. The second subtracts the fitted background. Spectra show every native pixel. The green true-background spectrum is a diagnostic control, not model output. Image panels use separate asinh stretches; consult the colorbars for counts.</p>
<p>One scalar normalization across both arms; 50-pixel bins fixed before evaluation; all bins count. Host attribution is a matched host-removal counterfactual with the same noise, masks, extraction weights and bands, refitting only the empirical background. Background-fit uncertainty is excluded from error bars. Human-failure and wrong-target rates are not assessed by an oracle-trace experiment.</p>
<p><a href="metrics.csv">All metrics CSV</a> · <a href="summary.json">Summary JSON</a> · <a href="protocol.json">Protocol and checkpoint provenance</a></p>
<img src="summary.png">'''+''.join(sections)+'</html>')
    return summary


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage4',required=True);parser.add_argument('--stage5',required=True)
    parser.add_argument('--generate',action='store_true');parser.add_argument('--seed',type=int,default=9042)
    parser.add_argument('--replicates',type=int,default=12);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();torch.set_num_threads(1)
    if args.output.exists() and any(args.output.iterdir()):raise FileExistsError(args.output)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.generate:generate_suite(args.root,seed=args.seed,replicates=args.replicates)
    checkpoints={'stage4':args.stage4,'stage5':args.stage5}
    protocol=dict(dataset_id=dataset_identity(args.root,verify=True),seed=args.seed,bin_pixels=BIN_PIXELS,
        diagnostic_version=2,native_bin_pixels=1,coarse_check_is_agreed_release_criterion=False,
        image_panels=['input including host and sky','input minus fitted background'],
        spectrum_display='all native pixels; residual panel also overlays coarse means',
        success_field_meaning='legacy numerical-validity flag only, never a science pass',
        checkpoint_sha256={k:sha256_file(Path(v)) for k,v in checkpoints.items()},checkpoints=checkpoints,
        oracle_inputs=['trace','seeing','scenario context'],split='validation templates; fresh diagnostic objects',
        holdout_opened=False,human_failure_rate_assessed=False,target_identification_assessed=False)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    jobs=settings_for_models(args.root,checkpoints)
    for job in jobs:job['output']=str(args.output)
    print(f'Generated/prepared {len(jobs)} new objects; evaluating actual Stage 4/5 extraction',flush=True)
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(evaluate_job,jobs):
            records.extend(result)
            with (args.output/'records.jsonl').open('a') as stream:
                for r in result:stream.write(json.dumps(json_safe(r))+'\n')
            print(f'{len(records)//3}/{len(jobs)} objects; finite={sum(r["success"] for r in records)}/{len(records)}',flush=True)
    print(json.dumps(render_summary(records,args.output),indent=2),flush=True)


if __name__=='__main__':main()
