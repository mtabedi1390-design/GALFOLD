"""Convert a JUnit XML report into the machine-readable test evidence for Gate G.

The readiness evaluator must be able to answer "did the mandatory contract tests
actually execute in ordinary CI?" without parsing a console log, so the CI job records
one case per test with its outcome and any skip reason.

Usage::

    python -m pytest --junitxml=/tmp/junit.xml ...
    python scripts/ci/junit_to_test_results.py /tmp/junit.xml docs/evidence/cohort128_loader
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence

MANDATORY = (
    "test_model_input_allowlist_excludes_every_target_map",
    "test_committed_archive_inventory_keeps_targets_out_of_the_inputs",
    "test_a_broken_split_fails_closed",
    "test_target_uses_genuine_stars_only_and_conserves_mass",
    "test_archive_ingestion_applies_the_frozen_transform_exactly_once",
    "test_the_loader_does_not_reach_the_legacy_oracle",
    "test_normalization_is_fitted_on_training_partitions_only",
    "test_dataset_refuses_a_manifest_that_breaks_the_contract",
)


def parse(path: Path) -> Dict[str, object]:
    tree = ET.parse(path)
    cases: List[Dict[str, object]] = []
    for case in tree.iter("testcase"):
        outcome = "passed"
        detail = ""
        for tag, label in (("skipped", "skipped"), ("failure", "failed"),
                           ("error", "error")):
            node = case.find(tag)
            if node is not None:
                outcome = label
                detail = (node.get("message") or "")[:400]
                break
        cases.append({
            "name": f"{case.get('classname', '')}::{case.get('name', '')}",
            "module": case.get("classname", ""),
            "outcome": outcome,
            "time_s": float(case.get("time") or 0.0),
            "detail": detail,
        })
    summary = {
        "total": len(cases),
        "passed": sum(1 for c in cases if c["outcome"] == "passed"),
        "failed": sum(1 for c in cases if c["outcome"] in ("failed", "error")),
        "skipped": sum(1 for c in cases if c["outcome"] == "skipped"),
    }
    mandatory = {}
    for name in MANDATORY:
        matches = [c for c in cases
                   if c["name"].split("::")[-1].split("[")[0] == name]
        mandatory[name] = {
            "executed": bool(matches),
            "outcomes": [c["outcome"] for c in matches],
            "ran_anywhere": any(c["outcome"] != "skipped" for c in matches),
        }
    return {
        "schema": "galfold.cohort128_loader.test_results/v1",
        "source": str(path),
        "summary": summary,
        "mandatory_contract_tests": mandatory,
        "mandatory_tests_all_executed": all(
            v["executed"] and v["ran_anywhere"] for v in mandatory.values()),
        "skips_covering_mandatory_contracts": [
            c["name"] for c in cases
            if c["outcome"] == "skipped"
            and c["name"].split("::")[-1].split("[")[0] in MANDATORY],
        "cases": cases,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("junit", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    payload = parse(args.junit)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "test_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["summary"], indent=1))
    print("mandatory contract tests all executed:", payload["mandatory_tests_all_executed"])
    for name, state in payload["mandatory_contract_tests"].items():
        print(f"  {state['outcomes'] or ['MISSING']}  {name}")
    return 0 if payload["mandatory_tests_all_executed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
