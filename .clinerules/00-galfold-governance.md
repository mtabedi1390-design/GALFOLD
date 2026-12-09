# Cline — GALFOLD repository rules

Before any task, read the root `AGENTS.md` and all mandatory documents listed there, especially `docs/AGENT_HANDOFF.md`, `docs/PROJECT_STATE.md` (if present), `docs/SCIENTIFIC_METHOD.md`, and `docs/EXECUTION_SAFETY.md`.

Treat `AGENTS.md` as the canonical project contract. Do not bypass its approval gates, branch rules, scientific evidence requirements, or protected-data rules.

Before editing, inspect the current branch, commit, working tree, repository tree, and relevant existing implementation. Do not assume the handoff is current. Work only on a task branch, keep changes focused, run and report relevant tests, and open a PR rather than merging to `main`.

Never claim access to TNG Lab or execution of a remote job unless an approved tool actually provides the access and returns the result. Never modify source simulation data, canonical products, shared environments, secrets, or protected resources without explicit approval.
