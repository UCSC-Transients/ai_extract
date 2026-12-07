"""Gate failures must survive CLI forwarding, serialization, and exit handling."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from ai_extract.training.residual_gates import ResidualGateSpec, check_spectrum_residuals, summarize_gate_results


def test_empty_and_nonfinite_evaluations_fail():
    spec = ResidualGateSpec()
    assert not summarize_gate_results([], spec).pass_all
    result = check_spectrum_residuals(np.array([np.nan, np.inf]), spec)
    report = summarize_gate_results([result], spec)
    assert report.n_spectra == 1
    assert not report.pass_all and result.fail_100


@pytest.mark.parametrize('failed', [False, True])
def test_cli_preserves_flags_and_failure_status(monkeypatch, tmp_path, failed):
    path = Path(__file__).resolve().parents[1] / 'ai_extract/tools/residual_gate_eval.py'
    spec = importlib.util.spec_from_file_location('gate_cli', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    gates = ResidualGateSpec()
    residual = np.full(10, np.inf if failed else 0.)
    report = summarize_gate_results([check_spectrum_residuals(residual, gates)], gates)
    def evaluate(*args, **kwargs):
        calls.append(kwargs)
        return report, int(failed), []
    monkeypatch.setattr(module, 'eval_residual_gates', evaluate)
    monkeypatch.setattr(module, 'plot_outliers', lambda *a, **k: [])
    output = tmp_path/'report.json'
    monkeypatch.setattr(sys, 'argv', ['eval', '--root', str(tmp_path), '--trace-param-model',
        '--deploy-center', '--center-checkpoint', 'center.pt', '--checkpoint', 'trace.pt',
        '--no-holdout', '--json-out', str(output)])
    if failed:
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 1
    else:
        module.main()
    assert len(calls) == 1
    assert calls[0]['split'] == 'validation'
    assert calls[0]['fixed_center_from_labels'] is False
    assert calls[0]['center_checkpoint'] == 'center.pt'
    result = json.loads(output.read_text())
    assert result['val']['n_evaluated'] == 1
    assert result['val']['pass_stability'] is not failed
    assert result['val']['pooled_max'] == (None if failed else 0.)


def test_stage4_skipping_plots_keeps_metrics_and_holdout_closed(monkeypatch):
    from ai_extract.training.stage4_trainer import Stage4Trainer, Stage4Config
    trainer = Stage4Trainer.__new__(Stage4Trainer)
    trainer.cfg = Stage4Config(skip_diags=True, holdout_diags='none')
    calls = []
    def records(subset, *args):
        calls.append(subset)
        return [{'obs': 'selected', 'fail': False}]
    monkeypatch.setattr(trainer, '_records_from_subset', records)
    val, holdout = trainer._run_diags(val_subset='val', holdout_subset='holdout', full_ds=None, bg_model=None)
    assert calls == ['val']
    assert len(val) == 1 and not holdout


def test_pipeline_wrapper_propagates_gate_failure(monkeypatch):
    import subprocess
    from ai_extract import run_stage2
    calls = []
    def fail(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(run_stage2.subprocess, 'run', fail)
    monkeypatch.setattr(sys, 'argv', ['run_stage2', '--skip-cache', '--skip-train'])
    with pytest.raises(subprocess.CalledProcessError):
        run_stage2.main()
    command, options = calls[0]
    assert options['check'] is True
    assert '--trace-param-model' in command and '--fixed-center-label' in command
    assert '--no-holdout' in command
    assert 'ai_extract.tools.residual_gate_eval' in command
