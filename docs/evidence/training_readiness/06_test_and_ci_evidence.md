# 06 — Test repair, regression coverage, and exact counts

Schema: `galfold.training_readiness.test_evidence/v1`
Artifacts: `logs/suite_no_torch.txt`, `logs/suite_with_torch.txt`, `logs/skips_with_torch.txt`,
`logs/collected_no_torch.txt`, `logs/collected_with_torch.txt`, `logs/per_file_mission3.txt`.

## 1. The defect in `tests/test_view_geometry.py`

**Before** (still present at `e9d2100`):

```python
VG.camera_frame = VG.frame_from_forward(VG.camera_forward(view))   # wrong on two counts
...
angles = {"O1": ...} if False else None                            # dead branch left in the test
```

Two independent problems:

1. **Module-level mutation.** The test assigned an attribute onto the imported module
   `galfold` audit script namespace (`VG`), not onto a fixture. After the first test ran, other
   tests — and any later import in the same process — saw a `camera_frame` that does not exist
   in the shipped module. Test order therefore changed behaviour.
2. **Wrong accessor.** `frame_from_forward` returns `(x, y, n)`, a 3-tuple, not a camera frame;
   binding it to a name that the shipped code exposes as a *matrix* accessor invited exactly the
   aliasing that occurred.

**After:**

```python
x, y, n = VG.frame_from_forward(VG.camera_forward(view))
...
# the dead `angles = {...} if False else None` line is gone
```

`VG` is now only read, never written. `cohort_contract.camera_frame` remains the single
authority for the matrix form.

## 2. Regression coverage added (3 tests)

| Test | What it pins |
| --- | --- |
| `test_geometry_module_is_not_mutated_by_the_tests` | `not hasattr(VG, "camera_frame")` **and** `callable(VG.frame_from_forward)` **and** `callable(CC.camera_frame)` — the module is not an alias surface for the contract |
| `test_geometry_results_do_not_depend_on_call_order` | the same geometry call yields identical results before and after the other module functions are exercised |
| `test_independent_geometry_does_not_import_the_producer` | an **AST** scan: exactly one `from galfold import cohort_contract as shipped` import, and it is function-local (`col_offset > 0`), so the geometry reconstruction cannot accidentally depend on the producer at module import time |

The third test deliberately does not use a substring search: a docstring and the function-local
import both contain the module name, so a text match produced a false failure on the first
attempt. The AST distinguishes module-level from local imports.

## 3. Exact counts, per environment — never summed across jobs

| Environment | Result | Notes |
| --- | --- | --- |
| Local venv, **no torch** (numpy 1.26.4, pandas 3.0.6, astropy, h5py, pyyaml) | **614 passed, 18 skipped** | mirrors the ordinary CI jobs, which install the package without the `torch` extra |
| Local venv, **torch 2.16.0** | **853 passed, 4 skipped, 2 warnings** | CPU execution only; the CUDA-enabled wheel was used but no GPU is present |

Why the difference: 14 modules/tests `importorskip("torch")`, and one whole module
(`test_canonical_adapter.py`) is skipped without torch. 853 − 614 = 239 tests execute only when
torch is importable; the remaining skips with torch are environmental:

| Skip (with torch present) | Reason |
| --- | --- |
| `test_cinematic_inference.py` | `PIL` not installed |
| `test_sensenova_international.py` | `keyring` not installed |
| `test_gpu_smoke.py` | CUDA not available |
| `test_leakage_control.py:109` | raw DR2 atlas not present; the committed-evidence checks above it ran |

**Never added together.** 614 and 851 are the same suite in two environments; the CI jobs run
three Python versions without torch and one with torch, and their counts are not interchangeable.

## 4. Mission-specific file counts

| File | Tests at `e9d2100` | Tests now |
| --- | --- | --- |
| `tests/test_view_geometry.py` | 21 | **24** (+3 regression) |
| `tests/test_spatial_domain.py` | 18 | 18 |
| `tests/test_resolution_study.py` | 14 | 14 |
| three-file total | **53** | 56 |
| `tests/test_canonical_adapter.py` | — | **12** (new) |

**Reconciliation of the "52 vs 53" discrepancy in earlier reports.** The three mission-3 files
were 21 + 18 + 14 = **53**, which is exactly what `docs/evidence/view_domain_resolution/vdr_contract_tests.log`
records (`53 passed`). The figure 52 in one summary came from adding category counts while a
fifth test had just been added to `test_resolution_study.py`; 51 → 52 → 53 is the actual history
of that file (initial, plus the non-divisible-factor test, plus the boundary case). No test was
lost: the log and the file counts agree at 53.

## 5. CI evidence

Run **52130311734** on `e9d2100` (the commit this mission branched from):

| Job | Conclusion |
| --- | --- |
| Python 3.11 — package, regression, and synthetic tests | success |
| Python 3.11 — PyTorch GCBP-U tests (torch extra) | success |
| Python 3.12 — package, regression, and synthetic tests | success |
| Python 3.10 — package, regression, and synthetic tests | success |
| 8 manual-dispatch-only jobs | skipped (not failures) |

Per-job test counts are **not** reported here: the job log endpoint returns `EOF` from this
sandbox (`gh api .../jobs/<id>/logs`), so quoting a number would mean inventing one. What is
claimed is the job conclusion, which is recorded by GitHub and is verifiable with
`gh run view 52130311734 --json jobs`.

This mission adds two files that must run in CI: `tests/test_canonical_adapter.py` (torch job)
and `src/galfold/canonical_adapter.py` (imported only by that test). The ordinary jobs collect
the adapter module without importing torch, because the test module skips at import.

## 6. What the tests do and do not prove

* They prove the adapter's shapes, camera basis, single plane-operator application, natural-log
  mass convention, refusal of inconsistent configuration, forward non-negativity, absence of a
  projection term without observed images, and finite gradients through the whole path.
* They do **not** prove reconstruction quality, because no model in this repository has been
  trained on the canonical dataset — and this mission ran no optimizer step.
* `test_objective_backpropagates_finite_gradients_through_the_adapter` performs a backward pass
  only: no optimizer is constructed and no parameter is updated.
