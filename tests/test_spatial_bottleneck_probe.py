"""Smoke-run the M1.7 spatial-bottleneck probe (measured + analytic parts)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch_spec = importlib.util.find_spec("torch")
pytestmark = pytest.mark.skipif(torch_spec is None, reason="torch not installed")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "m1_7_spatial_bottleneck_probes",
    ROOT / "scripts/analysis/m1_7_spatial_bottleneck_probes.py",
)
probes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probes)


def test_measured_single_resolution():
    row = probes.run_single(16, batch=1, views=2, image_hw=32)
    assert row["evidence_class"] == "MEASURED"
    assert row["passed"] is True
    assert row["params"] > 0
    assert row["step_seconds"] > 0
    assert row["losses"]["total"] == row["losses"]["total"]  # finite


def test_analytic_rows_scale_with_resolution():
    rows = [probes.analytic_row(r, batch=1, views=2, image_hw=32)
            for r in (16, 32, 64)]
    for row in rows:
        assert row["evidence_class"] == "ESTIMATED"
        assert row["train_total_bytes"] > 0
        assert row["step_flops"] > 0
    # activation+optimizer bytes must grow with voxel count
    assert rows[0]["train_total_bytes"] < rows[1]["train_total_bytes"] < rows[2]["train_total_bytes"]
    # decoder width is fixed: params grow only by one small Conv3d stage
    # per resolution doubling (8*8*27+8 = 1736 params) — negligible vs total
    assert rows[0]["params"] < rows[1]["params"] < rows[2]["params"]
    growth = (rows[2]["params"] - rows[0]["params"]) / rows[0]["params"]
    assert growth < 0.02
    # T4 fit flag must be boolean and computed from stated formulas
    assert isinstance(rows[-1]["fits_t4_memory_with_2x_headroom"], bool)
    assert rows[-1]["train_total_bytes"] < rows[-1]["t4_memory_bytes"]
