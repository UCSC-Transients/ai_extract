"""Cross-component regressions for lineage, evaluation, and checkpoint contracts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ai_extract.batch_generate_spectra import run_batch
from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.training.checkpoints import save_checkpoint, load_checkpoint
from ai_extract.training.provenance import dataset_identity, split_manifest, dataset_splits
from ai_extract.training.stage1_trainer import CenterSupervisedDataset, Stage1Config, Stage1Trainer, collate_extraction_batch
from ai_extract.training.stage4_bg_regime import ensure_bg_regime_labels


def test_seeded_datasets_match_and_cannot_be_overwritten(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    run_batch(3,str(a),seed=17); run_batch(3,str(b),seed=17)
    assert dataset_identity(a,verify=True) == dataset_identity(b,verify=True)
    with pytest.raises(FileExistsError): run_batch(3,str(a),seed=18)
    (a/'spectra/labels.csv').write_text((a/'spectra/labels.csv').read_text()+'\n')
    with pytest.raises(ValueError,match="changed after sealing"): dataset_identity(a,verify=True)


def test_holdout_is_disjoint_and_templates_are_grouped(synthetic_dataset):
    manifest = split_manifest(synthetic_dataset)
    assert split_manifest(synthetic_dataset,seed=12345) == manifest
    ds = CenterSupervisedDataset(str(synthetic_dataset/'input_params.csv'),str(synthetic_dataset))
    splits = dataset_splits(ds,synthetic_dataset)
    sets = [set(s.indices) for s in splits]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    assert set.union(*sets) == set(range(len(ds)))
    labels = pd.read_csv(synthetic_dataset/'spectra/labels.csv')
    for col in ('sn_spectrum','gal_spectrum'):
        assert labels.groupby(col)['split'].nunique().max() == 1


def test_checkpoints_reject_bundle_partial_and_oracle_deployment(tmp_path):
    model = Stage3SpectrumViT()
    path = tmp_path/'model.pt'
    save_checkpoint(model,path,mode="oracle-geometry-context")
    load_checkpoint(Stage3SpectrumViT(),path)
    with pytest.raises(ValueError,match="cannot be deployed"):
        load_checkpoint(model,path,deployment=True)
    payload=torch.load(path,weights_only=True);payload['state_dict'].pop('cls_token')
    torch.save(payload,path)
    before={k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(ValueError,match="keys/shapes"):load_checkpoint(model,path)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    torch.save({'center_state_dict':{},'trace_state_dict':{}},path)
    with pytest.raises(ValueError,match="Unsupported"):load_checkpoint(model,path)


def test_training_requires_explicit_oracle_mode_and_supported_batch_size():
    from ai_extract.training.stage4_trainer import Stage4Config, Stage4Trainer
    from ai_extract.training.stage5_trainer import Stage5Config, Stage5Trainer
    for config,trainer in ((Stage4Config,Stage4Trainer),(Stage5Config,Stage5Trainer)):
        with pytest.raises(ValueError,match="oracle-only"):trainer(config())
        with pytest.raises(ValueError,match="batch_size"):trainer(config(oracle_training=True,batch_size=2))
    with pytest.raises(ValueError,match="cannot unfreeze"):
        Stage4Trainer(Stage4Config(oracle_training=True,unfreeze_center=True))


def test_blank_regimes_are_used_without_mutating_sealed_labels(synthetic_dataset):
    path=synthetic_dataset/'spectra/labels.csv';before=path.read_bytes()
    annotated=ensure_bg_regime_labels(str(path))
    assert not annotated.bg_regime.isna().any()
    assert set(annotated.bg_regime) <= {'easy','soft','default','tough'}
    assert path.read_bytes()==before


def test_stage1_selection_changes_with_learned_weights(synthetic_dataset):
    from torch.utils.data import DataLoader
    cfg=Stage1Config(root=str(synthetic_dataset),device='cpu')
    trainer=Stage1Trainer(cfg);model=trainer._build_model()
    ds=CenterSupervisedDataset(str(synthetic_dataset/'input_params.csv'),str(synthetic_dataset))
    loader=DataLoader(ds,batch_size=2,collate_fn=collate_extraction_batch)
    first=trainer.metrics(model,loader)
    # Learned heads move while the independent classical baseline remains fixed.
    with torch.no_grad():
        model.head_blue.weight.zero_();model.head_blue.bias.fill_(8.)
        model.head_red.weight.zero_();model.head_red.bias.fill_(8.)
    second=trainer.metrics(model,loader)
    assert trainer._checkpoint_score(first) != trainer._checkpoint_score(second)
    assert first['classical_mae'] == second['classical_mae']


def test_stage2_rejects_stale_or_incomplete_targets(tmp_path,synthetic_dataset):
    from ai_extract.training.stage2_trainer import Stage2Config,Stage2Trainer
    path=tmp_path/'targets.json'
    path.write_text(json.dumps({'obs0001':{'blue':{'norm':[0]*9},'red':{'norm':[0]*9}}}))
    cfg=Stage2Config(root=str(synthetic_dataset),param_cache_json=str(path),device='cpu')
    with pytest.raises(ValueError,match="Stale"):Stage2Trainer(cfg)
    cache=json.loads(path.read_text());cache['__metadata__']={'schema':1,'dataset_id':dataset_identity(synthetic_dataset)}
    path.write_text(json.dumps(cache))
    with pytest.raises(ValueError,match="cover every observation"):Stage2Trainer(cfg)


def test_stage4_rejects_unwhitened_sky_objective():
    from ai_extract.training.stage4_trainer import Stage4Config, Stage4Trainer
    with pytest.raises(ValueError, match="not noise-normalized"):
        Stage4Trainer(Stage4Config(oracle_training=True, sky_line_ratio_weight=0.05))
