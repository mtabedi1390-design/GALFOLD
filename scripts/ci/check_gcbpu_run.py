"""Assert that the GCBP-U test module really executed under CI.

The 3.10-3.12 jobs install ``.[test,tng,model-mesh]`` without torch, so
``tests/test_gcbpu.py`` collects to a single importorskip skip there. The
dedicated torch job must therefore *prove* execution: this checker reads the
JUnit XML and fails when the module was skipped, under-collected, or red.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

MIN_TESTS = 50


def main(path: str) -> int:
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root[0]
    tests = int(suite.get("tests", "0"))
    skipped = int(suite.get("skipped", "0"))
    bad = int(suite.get("failures", "0")) + int(suite.get("errors", "0"))
    print(f"junit report {path}: tests={tests} skipped={skipped} failures+errors={bad}")
    problems = []
    if tests < MIN_TESTS:
        problems.append(f"only {tests} tests executed, expected >= {MIN_TESTS}")
    if skipped:
        problems.append(f"{skipped} tests were skipped (torch extra not in effect?)")
    if bad:
        problems.append(f"{bad} tests failed or errored")
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1
    print("OK: GCBP-U tests executed, none skipped, none failing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gcbpu.xml"))
