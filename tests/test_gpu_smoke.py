"""Tests for the GALFOLD functional smoke path (CPU always; CUDA when present).

The CPU tests prove the smoke runs the real model/optimizer path and
reports honestly; GPU-specific assertions skip when CUDA is unavailable
so CPU-only environments (including GitHub Actions) stay green.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from galfold.smoke import main, run_functional_smoke  # noqa: E402


def test_cpu_smoke_passes_and_reports_metadata():
    result = run_functional_smoke(device="cpu", seed=0)
    assert result["passed"], result["reasons"]
    assert result["device"] == "cpu"
    assert result["gpu"] is None
    assert result["parameter_count"] > 0
    assert result["environment"]["torch"] == torch.__version__
    # loss decomposition present and finite
    for key in ("spatial_nll", "mass_huber", "kl", "projection_mse", "total"):
        assert key in result["loss_components"]
        assert result["loss_components"][key] == result["loss_components"][key]
    assert result["loss_components"]["total"] > 0
    assert result["optimizer"].startswith("Adam")
    assert result["step_wall_time_s"] > 0
    assert result["wall_time_s"] > 0


def test_cpu_smoke_is_deterministic_for_seed():
    a = run_functional_smoke(device="cpu", seed=0)
    b = run_functional_smoke(device="cpu", seed=0)
    assert a["passed"] and b["passed"]
    assert a["loss_components"] == b["loss_components"]


def test_require_cuda_fails_on_cpu_only_environment():
    if torch.cuda.is_available():
        pytest.skip("CUDA present; failure path not reachable here")
    result = run_functional_smoke(device="cpu", require_cuda=True)
    assert not result["passed"]
    assert any("CUDA" in r for r in result["reasons"])


def test_auto_device_resolves():
    result = run_functional_smoke(device="auto")
    assert result["passed"], result["reasons"]
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert result["device"] == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_smoke_passes_with_gpu_metadata():
    result = run_functional_smoke(device="cuda", require_cuda=True)
    assert result["passed"], result["reasons"]
    assert result["device"].startswith("cuda")
    assert result["gpu"] is not None
    assert result["gpu"]["name"]
    assert result["gpu"]["peak_allocated_mib"] > 0
    assert result["gpu"]["total_memory_gib"] > 0


def test_cli_writes_json_and_exit_codes(tmp_path, capsys):
    out = tmp_path / "smoke.json"
    rc = main(["--device", "cpu", "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["test"] == "galfold_functional_smoke"
    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] is True
