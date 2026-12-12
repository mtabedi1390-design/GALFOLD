# GALFOLD — AI Agent and Model Credit Usage Plan

**Scope:** LLM/API usage and coding-agent execution only.  
**Excluded:** GPU rental, hardware, storage, and model-training compute grants.

## Operating model

The initial pilot will use a small collective of up to four concurrent work roles, not an unrestricted swarm. The roles are task functions and may be fulfilled by different providers or models:

| Work role | Main work | Preferred capability |
|---|---|---|
| Research analyst | Literature comparison, method synthesis, source-backed summaries | Strong reasoning and long-context LLM |
| Pipeline engineer | Bounded implementation, refactoring, tests, repository tasks | Coding agent with file/tool access |
| Scientific reviewer | Independent review of physics, units, assumptions, and numerical interpretation | Strong reasoning model, preferably independent from implementation |
| Test and evidence reviewer | Test design, regression analysis, acceptance evidence, reproducibility checks | Coding/reasoning model with test-output inspection |

These roles are a pilot design, not a claim that a persistent autonomous multi-agent system is already implemented. Existing repository agent instructions and role definitions provide a starting point; scheduling, metering, and provider integrations must be verified before describing them as operational.

## Requested credit envelope

The initial sponsorship target is **up to USD 5,000 equivalent** in provider-native API and agent credits over 90 days. This is a requested ceiling for planning and fundraising, not a measured cost forecast.

The provisional allocation below is a planning guide. It will be revised after a metered baseline and does not imply that credits from different providers are fungible.

| Use category | Planning share | Examples |
|---|---:|---|
| Coding-agent sessions | 35% | Agent work units, hosted coding sessions, repository implementation |
| Scientific reasoning and research synthesis | 30% | LLM API tokens for methodology, architecture, and research analysis |
| Independent review and cross-model checks | 20% | Second-model critique, code review, assumption checks |
| Routine low-cost model tasks | 10% | Summaries, structured extraction, issue triage, documentation drafts |
| Research/search APIs and contingency | 5% | Agentic search or unexpected task needs |

If a grant supports only one category (for example, Claude API credits or Devin ACUs), the allocation will be adapted to that provider rather than treated as cash.

## Workload sequence

### Stage A — Baseline and instrumentation

- Establish a small number of repeatable tasks.
- Record provider, exact model, prompt/task identifier, input and output token counts or agent work units, latency, result status, and human acceptance.
- Measure the cost of a completed, accepted task rather than relying on nominal model prices.
- Compare a capable model with a lower-cost model on the same bounded tasks.

### Stage B — Four-role pilot

- Run no more than four concurrent work roles.
- Keep implementation and independent scientific review separate where practical.
- Use small tasks with explicit file scopes and acceptance tests.
- Require a human decision before integration into the default branch.
- Record disagreements and failed attempts instead of hiding them.

### Stage C — Scale only with evidence

Increase concurrency or model spend only when the pilot demonstrates lower review burden, improved test coverage, faster completion, or materially better scientific/engineering quality per credit consumed.

## Metering schema

A machine-readable usage ledger should record at least:

- timestamp_utc
- provider
- model_or_agent_product
- task_id
- role
- session_id (non-secret identifier)
- input_tokens
- output_tokens
- cached_tokens (when exposed)
- agent_work_units (when exposed)
- provider_reported_cost (when exposed)
- task_status
- human_acceptance
- commit_or_artifact_ref

Do not store API keys, authorization headers, private account identifiers, or full private provider responses in this ledger.

## Routing and budget controls

- Use high-capability models for difficult science, architecture, and independent critique.
- Use lower-cost models for routine summaries and structured transformations.
- Avoid sending the same large context repeatedly; use concise, versioned handoff notes.
- Set provider-side spending limits whenever available.
- Set per-task token or work-unit ceilings and stop conditions.
- Do not retry failed requests indefinitely.
- Do not spawn additional agents unless there are independent tasks and sufficient credit budget.
- Do not allow an agent to approve its own scientific result or merge its own change.
- Keep agent-generated changes on isolated branches or worktrees until reviewed.

## Success measures

The pilot should report:

1. Cost per accepted task, separated by provider and model.
2. Percentage of agent-generated changes accepted after review.
3. Test pass rate and regression count.
4. Review defects found before merge.
5. Time from task assignment to accepted result.
6. Number of scientific claims supported by traceable evidence.
7. Failed tasks, duplicated work, and unresolved disagreements.
8. Credit consumption compared with the allocated budget.

A large number of tokens, sessions, or lines of generated code is not a success metric by itself.

## Data and scientific safeguards

- Keep raw TNG and CAMELS files outside Git and do not upload large simulation files to model providers by default.
- Use small synthetic fixtures and compact metadata for routine debugging.
- Preserve the distinction between stellar mass projections and instrument-space light observations.
- Never treat an LLM's answer as evidence that a physical claim is correct.
- Require traceable sources for literature claims and reproducible tests for software claims.
- Preserve galaxy-level split integrity and avoid projection-level train/test leakage.
- Follow the data and API terms of each provider, including regional eligibility and retention settings.

## End-of-pilot report

The final report will include a usage summary, successful and failed task examples, accepted commits, test evidence, unresolved issues, provider-specific credit consumption, and a recommendation on whether further support is justified.
