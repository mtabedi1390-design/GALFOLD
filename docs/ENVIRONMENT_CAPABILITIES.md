# GALFOLD Environment Capabilities

Updated: 2026-12-10. Statuses reflect direct evidence, not prior conversation or plugin presence.

| Resource | Status | Verification evidence |
|---|---|---|
| Local GALFOLD repository | CONNECTED | Workspace `D:\GALFOLD`; Git branch and HEAD inspected. |
| Codex project cycle runner | BLOCKED | Fresh process read persistent project memory and launched Scout/Validator with full packets; latest run captured a 45-test pass and boundary-probe failure, then exited 124 after 900s without structured completion. Evidence: `outputs/codex_cycles/20261210T064038Z-61d9e62c/`. |
| GitHub repository | CONNECTED | `origin` points to `https://github.com/mtabedi1390-design/GALFOLD.git`; `git ls-remote origin HEAD` exited 0 and returned `1cab93ef9b3c63b4354f1930dc3cbf5216e5fffa`. No `gh` CLI or process `GITHUB_TOKEN`; write access not tested. |
| TNG API | BLOCKED | No `TNG_API_KEY` in process, user, or machine environment. No API request made. |
| TNG Lab / JupyterLab | UNVERIFIED | No connected execution/browser capability has been verified in this cycle. |
| Google Colab | NOT_CONFIGURED | No `colab` CLI detected; no runtime verification. |
| Kaggle | NOT_CONFIGURED | No Kaggle credential files found in the checked user profile; no runtime verification. |
| CUDA/GPU | UNVERIFIED | `nvidia-smi` is not installed; no GPU runtime verification. |
| OpenRouter | BLOCKED | User config registers a secondary endpoint. `OPENROUTER_API_KEY` is present in the user environment; its value was not logged. The public catalog listed all five slugs and tool parameters, but an authenticated Responses API POST from this environment failed because the remote host forcibly closed the connection. No model/tool/reasoning execution was verified. Native provider remains primary. |

## Dataset presence

- Canonical TNG50 data is not verified in the inspected workspace. The shallow file scan found two ignored synthetic projection NPZ outputs under `outputs/`, not simulation data.
- Never use these synthetic artifacts as canonical data or commit them.
- A broader mounted-storage check requires explicit paths supplied by the actual environment; do not scan unrelated drives recursively.
