# Focused test execution — 18 December 2026

## Exact command

Executed from the extracted source snapshot of the uploaded handoff archive:

```bash
PYTHONPATH=src python -m pytest -q \
  tests/test_cvae3d.py \
  tests/test_volumes.py \
  tests/test_validation.py \
  tests/test_camera_gauge.py \
  tests/test_leakage_control.py
```

## Result

```
..............................................s.                         [100%]
47 passed, 1 skipped in 3.59s
```

The skipped test checks that the real DR2 atlas files are present before
inspecting the image-input manifest. The raw FITS atlas is intentionally absent
from the ZIP and remains outside Git.

## Full suite

A full `PYTHONPATH=src python -m pytest -q` run was attempted. The process
reached approximately 40% of collected tests and exceeded the 120-second
execution limit. It did not produce a terminal pass/fail summary. Treat the
full suite as **inconclusive**, not passing.

## Scope

These results apply to the extracted archive source snapshot used for this
focused run. They are not a substitute for CI on the final GitHub branch SHA.
The GitHub Actions result for the exact imported commit must be checked before
the full repository suite is described as green.
