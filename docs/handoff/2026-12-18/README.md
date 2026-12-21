# M1.5 handoff archive and recovery notes

This directory preserves the original handoff evidence and its audit context.
It does not contain raw TNG FITS/HDF5 inputs, credentials, arrays, or checkpoints.

## Source provenance

- Original handoff ZIP: `GALFOLD-M1.5-CODEX-LIGHTNING-HANDOFF.zip`
- ZIP SHA-256: `dd5b70d1e49176bb0e82527c085f2e227752566a41e9d03ffe2d8b6e8ba32ad9`
- Original branch: `handoff/m1.5-codex-pytorch-lightning`
- Original HEAD: `a10f8db5e74a6de46a56470b525b1e9186bc4a23`
- Original branch base: `main` at `91664561adf4ad3547d905126945586e132e080b`
- Original bundle: `GALFOLD-handoff.bundle` (contained in the ZIP; retains the
  original 34-commit history).

The import branch is based on the current GitHub `main` tip, not the older base
above. It carries the source changes as an audited import commit and preserves
the original provenance metadata here. It intentionally does not publish the
local OpenHands memory file.

## Files

- `provenance/ORIGINAL_PROVENANCE.txt`: original branch, commit, environment,
  and history metadata.
- `provenance/ORIGINAL_TEST_RESULTS.txt`: exact pre-audit test output.
- `experiment_records/`: machine-readable M1.5 and CIC-volume records.
- `../../AGENT_HANDOFF_M1_5.md`: full engineering handoff, followed by a dated
  audit addendum.
- `../../GRADIENT_AUDIT_2026-12-21.md`: corrected derivative, extended
  finite-difference audit, projection-term repair, tests, and limits. (The
  original `GRADIENT_AUDIT_2026-12-18.md` referenced in the handoff was not
  part of the GitHub import.)
- `../../STATUS_2026-12-18.md`: current scientific/engineering status.

## M1.5 data required to reproduce

The raw files are not included. The original recovery document records:

- Canonical cutout SHA-256:
  `a8174f179989aa86219bb970ccff6ac1a0b35784a5301d6e6908bcc6c4efc58a`
- DR2 `skirt_atlas2.tar.gz` SHA-256:
  `41f1bc36e03fd1a260d348218f3241b0f165840d72f41aae563ce19367d84272`

Verify exact artifacts before reproducing any experiment. Scripts in the
original environment used `/workspace/galfold-data/...`; parameterize the data
root before treating the workflow as portable.
