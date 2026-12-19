---
name: galfold-work-cycle
description: Run one bounded, evidence-driven GALFOLD research work package using persistent project memory, specialized agents, deterministic verification, and explicit stop conditions.
---

# GALFOLD bounded work cycle

Use this skill for any autonomous GALFOLD roadmap task or when resuming work in a fresh Codex session.

## Start from persistent project state

1. Read `docs/PROJECT_STATE.md` before source inspection.
2. Check `git status --short --branch`, current HEAD, and any pre-existing user changes. Never overwrite or clean them.
3. Read the relevant `ROADMAP.md` package and dependencies, relevant entries in `docs/DECISIONS.md`, and the relevant definitions/rules in `docs/science/METRICS.md` and `docs/science/VERIFICATION.md`.
4. Select exactly one dependency-satisfied work package with status `READY`. Do not silently promote `PENDING` or `BLOCKED` work.
5. Identify the Task ID. State verified facts, assumptions, and conflicts before implementation.

## Required delegated-task packet

Before every agent task, the primary orchestrator must include, in the task message, the relevant contents of all five sources: `PROJECT_STATE.md`, relevant `DECISIONS.md` entries, the complete assigned work package from `ROADMAP.md`, relevant `METRICS.md` definitions, and relevant `VERIFICATION.md` rules. The path names alone are not sufficient. Agents must read this packet before exploring source and must return Task ID, verified facts, assumptions, decision conflicts, evidence, and concise findings.

- `scout-summarizer`: read-only mapping first; normally 250–300 words; never edits.
- `pipeline-engineer`: bounded implementation only, follows decisions, adds focused tests when assigned, never updates authoritative memory.
- `physics-auditor`: independent read-only scientific audit for scientific/numerical changes.
- `test-validator`: independent testing; preserves existing contracts, never weakens tests or accesses canonical data for synthetic tasks.

Codex runtime agent IDs use underscores: `scout_summarizer`, `pipeline_engineer`, `physics_auditor`, and `test_validator`. They map to the hyphenated project role labels above because Codex rejects hyphens in delegated `agent_name` values. Use the runtime IDs when spawning an agent.

Run independent read-heavy work in parallel when useful, but no more than four subagents. Wait for results and resolve differences using source/test evidence, not majority voting. Delegate only agents relevant to the task. The main orchestrator is the sole owner of authoritative project-memory changes.

## Execute one package

1. Inspect the smallest relevant set of files and tests.
2. Preserve historical baselines and source data. Back up each existing configuration file before editing it.
3. Make the smallest changes within the package. Do not alter research objectives or acceptance criteria without a new decision.
4. Run the narrowest deterministic tests, then relevant regressions. Record exact commands, exit codes, pass/fail/skip counts, and artifact paths.
5. Request a read-only physics audit when scientific meaning, units, accounting, geometry, leakage, or uncertainty is affected. Request independent validation for implementation work.
6. Compare agent findings, inspect the final diff, and distinguish synthetic/software evidence from canonical-data or astrophysical validation.

## Bounded repair policy

Allow at most three repair attempts after the initial execution for a work package. For each failed check, capture the actual error, identify its root cause, make the smallest package-scoped correction, rerun the failed check, and rerun relevant regressions. Do not delete tests, loosen tolerances without scientific justification, substitute synthetic for production evidence, or repeat an identical failed attempt. If unresolved after three repairs, set the package to `BLOCKED` and retain diagnostics.

## Record and stop

Only after a check passes, update relevant authoritative memory: append a decision only when a new decision is needed; update `PROJECT_STATE.md`, `WORK_LOG.md`, and `ROADMAP.md`; update metric/verification status only when supported by evidence. Keep project state concise and preserve the append-only decision history. Never mark a package `VERIFIED` without inspectable evidence.

The runner explicitly selects `gpt-6-luna`, matching the saved user model, because the inherited `gpt-6.1-terra` alias was rejected by the ChatGPT account. It sets `approval_policy="never"` only for its noninteractive child process and explicitly keeps the `workspace-write` sandbox; it does not rewrite the user global approval policy. Each outer iteration starts a new Codex process. Reconstruct context from `PROJECT_STATE.md`, `ROADMAP.md`, relevant `DECISIONS.md`, current Git status, and scoped source/test files. Do not use conversation history as authoritative state.

Run only one package per process/cycle. Respect the configured cycle limit and stop after the final evidence report. Never push, commit, merge, download large simulation data, alter external infrastructure, modify files outside the repository, or continue as a background daemon. A denied permission is a clear `BLOCKED` outcome.

## Required final report

Return Task ID; changed files; agent names actually run; exact verification commands and results; evidence paths; verified facts; assumptions; decision conflicts; final state (`VERIFIED`, `BLOCKED`, or `IN_PROGRESS`); and the next eligible task. Do not report configuration as tested behavior.
