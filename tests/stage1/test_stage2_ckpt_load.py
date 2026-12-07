"""Strict Stage 2 checkpoint round-trip replaces the obsolete wrapped-center migration."""
import torch
from ai_extract.models.trace_param_vit import TraceParamViT, load_trace_param_vit_checkpoint
from ai_extract.training.checkpoints import save_checkpoint

def test_trace_weights_round_trip(tmp_path):
    source=TraceParamViT();path=tmp_path/"trace.pt"
    save_checkpoint(source,path)
    target=TraceParamViT()
    missing,unexpected=load_trace_param_vit_checkpoint(target,str(path),torch.device("cpu"))
    assert not missing and not unexpected
    assert all(torch.equal(v,target.state_dict()[k]) for k,v in source.state_dict().items())
