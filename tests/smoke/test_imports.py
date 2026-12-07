def test_import_ai_extract():
    import ai_extract
    import ai_extract.train_stage1
    import ai_extract.train_stage3
    import ai_extract.training.stage3_trainer
    import ai_extract.training.stage4_trainer
    import ai_extract.train_stage4
    import ai_extract.synthetic.generate
    import ai_extract.utils.profile_analysis


def test_import_stage_models():
    from ai_extract.models.stage1_center_only.vit_center_model import CenterViTWithProfiles
    from ai_extract.models.stage2_center_trace_model import Stage2CenterTraceViT

    assert CenterViTWithProfiles is not None
    assert Stage2CenterTraceViT is not None
