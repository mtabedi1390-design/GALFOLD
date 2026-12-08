# GALFOLD GitHub ↔ TNG Lab execution architecture

**Status:** Hybrid handoff implemented in the repository; TNG-side execution is user-approved and session-bound. No self-hosted runner is installed.

## Why this design

The repository is public and the TNG Lab account can access valuable simulation data. GitHub warns that self-hosted runners are not guaranteed to be clean or ephemeral and that untrusted pull-request code can compromise the runner host. Therefore this project must not automatically execute arbitrary GitHub workflow code on the TNG Lab machine.

Official security guidance:
- https://docs.github.com/en/actions/reference/security/secure-use
- https://docs.github.com/en/organizations/managing-organization-settings/disabling-or-limiting-github-actions-for-your-organization

TNG's documented remote-development option is VS Code connected to the existing Jupyter server. It is not a guarantee that a persistent background service or self-hosted Actions runner is permitted:
- https://www.tng-project.org/data/forum/topic/720/connecting-vscode-to-the-tng-lab-for-remote-analys/

## Implemented flow

1. A push to `phase-0.3/ellipsoidal-comparison` runs synthetic regression tests on a GitHub-hosted runner.
2. Pull requests run the same synthetic tests. No workflow job targets TNG Lab.
3. The TNG Lab user starts a notebook cell explicitly. The cell:
   - checks the latest branch commit against a successful CI run for the *same SHA*;
   - clones or updates a separate code checkout at `/home/tnguser/galfold-code`;
   - performs a normal checkout during the initial clone (not `--no-checkout`), so the first cleanliness check does not mistake intentionally absent working-tree files for local deletions;
   - refuses to overwrite local changes;
   - leaves `/home/tnguser/galfold/data` and `/home/tnguser/galfold/results` untouched;
   - runs synthetic tests in TNG Lab;
   - requires an explicit `RUN_PRODUCTION = True` edit before production analysis.
4. Production outputs stay outside the Git checkout and the canonical HDF5 is never uploaded to GitHub.

## Why this is not yet push-to-TNG automatic

TNG Lab is a managed Jupyter environment. We have not established that it supports a persistent background daemon, inbound webhook, or GitHub self-hosted runner, and we do not have administrator approval for those capabilities. A notebook kernel is not a durable always-on worker: it may stop when the session ends.

Thus the safe current behavior is **automatic CI + one-click/manual TNG synchronization and explicit production approval**. Do not describe this as immediate push-triggered remote execution.

## TNG Lab one-cell controller

Run this cell from the TNG Lab Python 3.11 kernel. It uses the standard library for GitHub API checks and Git, and assumes `pytest`, `numpy`, and `h5py` are available in the TNG environment.

Set `RUN_PRODUCTION = True` only when intentionally authorizing the canonical production analysis. The default is `False`.

```python
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
import json, subprocess, sys
from datetime import datetime, timezone

OWNER = "mtabedi1390-design"
REPO = "GALFOLD"
BRANCH = "phase-0.3/ellipsoidal-comparison"
WORK = Path("/home/tnguser/galfold-code")
DATA_ROOT = Path("/home/tnguser/galfold")
INPUT = DATA_ROOT / "data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5"
OUTPUT_ROOT = DATA_ROOT / "results/diagnostics"
RUN_PRODUCTION = False  # Explicitly change to True to authorize the real-data run.

def cmd(args, cwd=None):
    p = subprocess.run(args, cwd=cwd, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print("$", " ".join(map(str, args)))
    print(p.stdout)
    if p.returncode:
        raise RuntimeError(f"Command failed ({p.returncode}): {args[0]}")
    return p.stdout.strip()

def github_json(url):
    req = Request(url, headers={
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "GALFOLD-TNG-Lab-Bridge"
    })
    with urlopen(req, timeout=30) as response:
        return json.load(response)

# 1. Resolve the current remote branch SHA.
remote_line = cmd([
    "git", "ls-remote",
    f"https://github.com/{OWNER}/{REPO}.git",
    f"refs/heads/{BRANCH}"
])
remote_sha = remote_line.split()[0]

# 2. Require successful CI for exactly this commit.
query = urlencode({
    "branch": BRANCH, "event": "push",
    "status": "completed", "per_page": 30
})
runs_url = (
    f"https://api.github.com/repos/{OWNER}/{REPO}/actions/workflows/"
    f"phase-0-3-tests.yml/runs?{query}"
)
runs = github_json(runs_url).get("workflow_runs", [])
matching = [r for r in runs if r.get("head_sha") == remote_sha
            and r.get("conclusion") == "success"]
if not matching:
    raise RuntimeError(
        "STOP: latest branch commit has no successful CI run for the exact SHA. "
        "Wait for GitHub Actions or inspect the failed run."
    )

print("CI PASS for exact commit:", remote_sha)

# 3. Clone into a separate code directory; never turn the data directory into a Git checkout.
if not WORK.exists():
    cmd([
        "git", "clone", "--filter=blob:none",
        "--single-branch", "--branch", BRANCH,
        f"https://github.com/{OWNER}/{REPO}.git", str(WORK.parent / (WORK.name + ".tmp"))
    ])
    temp = WORK.parent / (WORK.name + ".tmp")
    temp.rename(WORK)

if not (WORK / ".git").exists():
    raise RuntimeError(f"{WORK} exists but is not a Git checkout; inspect it manually.")

status = cmd(["git", "status", "--porcelain"], cwd=WORK)
if status:
    raise RuntimeError(
        "STOP: code checkout has local modifications. Preserve and inspect them; "
        "the controller will not overwrite them."
    )

cmd(["git", "fetch", "--no-tags", "origin", BRANCH], cwd=WORK)
cmd(["git", "checkout", "--detach", remote_sha], cwd=WORK)
actual_sha = cmd(["git", "rev-parse", "HEAD"], cwd=WORK)
if actual_sha != remote_sha:
    raise RuntimeError("Checked-out SHA differs from the CI-validated SHA.")

# 4. Confirm original data directory remains separate and present.
if not INPUT.is_file():
    raise FileNotFoundError(f"Canonical input not found: {INPUT}")
if not OUTPUT_ROOT.is_dir():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# 5. Run the same synthetic suite in the TNG Python environment.
cmd([sys.executable, "-m", "pytest", "-q",
     "tests/test_ellipsoidal_estimators.py"], cwd=WORK)

print("CODE SYNC + SYNTHETIC TESTS PASSED")
print("CODE CHECKOUT:", WORK)
print("DATA INPUT:", INPUT)
print("PRODUCTION AUTHORIZED:", RUN_PRODUCTION)

# 6. Real-data execution is a separate explicit action.
if RUN_PRODUCTION:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUTPUT_ROOT / f"phase_0_3_ellipsoidal_comparison_{stamp}"
    cmd([
        sys.executable,
        str(WORK / "scripts/analysis/compare_ellipsoidal_estimators.py"),
        "--input", str(INPUT),
        "--output-dir", str(out),
        "--rhalf-kpc", "3.2259019244058598"
    ], cwd=WORK)
    print("RESULT_DIRECTORY =", out)
else:
    print("Production run skipped. Set RUN_PRODUCTION=True only when ready.")
```

## Security and operational rules

- Never put a TNG API token, Jupyter token, SSH key, or personal access token in the repository or notebook output.
- Never trigger the TNG-side controller from `pull_request` or run unreviewed branch code against the simulation mount.
- The controller pins the code to the exact SHA with a successful CI run.
- The controller uses a separate code checkout. Existing data and results directories are not moved, reset, or committed.
- The real-data run is disabled by default and requires a deliberate user edit.
- Do not install a persistent runner or daemon unless TNG administrators explicitly confirm that it is allowed and the security model is approved.
