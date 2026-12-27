"""Integration test for the R1 controlled comparison script.

Runs the real experiment at a tiny budget and checks the properties that make
its numbers meaningful: the baseline is exactly iteration 0 of R1, total mass
is untouched by refinement, both variants share the initialiser, and the
sensitivity sweeps really ran.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import aggregate_r1_runs  # noqa: E402
import run_r1_comparison  # noqa: E402

TINY = [
    "--quick", "--n-systems", "16", "--out-vox", "8",
    "--vae-steps", "20", "--refiner-steps", "12", "--noise-sweep", "0.15",
]


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    out = tmp_path_factory.mktemp("r1") / "compare.json"
    code = run_r1_comparison.main(TINY + ["--out", str(out)])
    assert code == 0
    return json.loads(out.read_text()), out


class TestExperimentStructure:
    def test_three_variants_are_evaluated_on_both_splits(self, comparison):
        payload, _ = comparison
        for split in ("val", "test"):
            entry = payload["evaluation"][split]
            assert set(entry) == {"baseline", "r1_1", "r1_2"}
            for name in ("r1_1", "r1_2"):
                # records include iteration 0 (the initial reconstruction)
                assert len(entry[name]["iterations"]) == int(name[-1]) + 1

    def test_baseline_is_iteration_zero_of_r1(self, comparison):
        payload, _ = comparison
        for split in ("val", "test"):
            entry = payload["evaluation"][split]
            baseline = entry["baseline"]["final"]
            for name in ("r1_1", "r1_2"):
                first = entry[name]["iterations"][0]
                assert first["tv_mean"] == pytest.approx(baseline["tv_mean"], abs=1e-9)
                assert first["projection_mse_clean_mean"] == pytest.approx(
                    baseline["projection_mse_clean_mean"], abs=1e-9
                )

    def test_mass_error_is_untouched_by_refinement(self, comparison):
        payload, _ = comparison
        for split in ("val", "test"):
            entry = payload["evaluation"][split]
            base = entry["baseline"]["mass_rel_err_mean"]
            for name in ("r1_1", "r1_2"):
                assert entry[name]["mass_rel_err_mean"] == pytest.approx(base, abs=1e-9)

    def test_per_iteration_metrics_are_finite_and_complete(self, comparison):
        payload, _ = comparison
        for split in ("val", "test"):
            for name in ("r1_1", "r1_2"):
                for record in payload["evaluation"][split][name]["iterations"]:
                    for key in (
                        "tv_mean", "projection_mse_clean_mean", "observation_loss",
                        "enclosed_mass_l1_mean", "half_mass_radius_rel_err_mean",
                    ):
                        assert np.isfinite(record[key]), (split, name, key)

    def test_parameter_counts_are_shared_across_iterations(self, comparison):
        payload, _ = comparison
        counts = payload["parameter_counts"]
        assert counts["iterations_1"]["refiner"] == counts["iterations_2"]["refiner"]

    def test_sensitivity_sweeps_ran(self, comparison):
        payload, _ = comparison
        views = payload["sensitivity"]["view_count"]
        assert set(views) == {"1", "2", "3"}
        assert payload["sensitivity"]["noise"], "noise sweep produced no records"
        for record in payload["sensitivity"]["noise"].values():
            assert np.isfinite(record["r1_2_tv_mean"])
            assert np.isfinite(record["baseline_tv_mean"])

    def test_units_and_provenance_are_declared(self, comparison):
        payload, _ = comparison
        assert "dimensionless" in payload["units"]["observation_loss"]
        assert payload["config"]["inference"].startswith("prior-only")
        assert payload["config"]["precision"].startswith("fp32")


class TestAggregation:
    def _write(self, tmp_path, name, tv_values):
        payload = {
            "evaluation": {
                "test": {
                    "baseline": {"final": {"tv_mean": tv_values[0]}},
                    "r1_1": {"final": {"tv_mean": tv_values[1]}},
                    "r1_2": {"final": {"tv_mean": tv_values[2]}},
                }
            }
        }
        for variant in ("baseline", "r1_1", "r1_2"):
            record = payload["evaluation"]["test"][variant]["final"]
            for metric in (
                "projection_mse_clean_mean", "observation_loss",
                "enclosed_mass_l1_mean", "half_mass_radius_rel_err_mean",
            ):
                record[metric] = 1.0
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        return path

    def test_aggregate_reports_improvement_per_seed(self, tmp_path, capsys):
        paths = [
            self._write(tmp_path, "s0.json", (0.50, 0.40, 0.35)),
            self._write(tmp_path, "s1.json", (0.45, 0.39, 0.33)),
        ]
        assert aggregate_r1_runs.main([str(p) for p in paths]) == 0
        out = capsys.readouterr().out
        assert "better in every seed: True" in out

    def test_aggregate_refuses_to_hide_a_regression(self, tmp_path, capsys):
        paths = [
            self._write(tmp_path, "s0.json", (0.50, 0.40, 0.35)),
            self._write(tmp_path, "s1.json", (0.40, 0.42, 0.44)),
        ]
        assert aggregate_r1_runs.main([str(p) for p in paths]) == 0
        out = capsys.readouterr().out
        assert "better in every seed: False" in out
