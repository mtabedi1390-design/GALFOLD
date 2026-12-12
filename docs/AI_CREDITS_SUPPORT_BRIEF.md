# GALFOLD — AI Model and Agent Credits Support Brief

**Support sought:** in-kind credits for LLM API usage and coding-agent execution.  
**Not requested under this proposal:** GPU instances, compute hardware, cloud storage, cash, or equity.

## Project

GALFOLD is an independent computational-astrophysics research project investigating probabilistic inference of plausible three-dimensional stellar structure from incomplete two-dimensional astronomical information.

The scientific problem is underdetermined: a projected image does not uniquely encode line-of-sight structure. The long-term research objective is therefore a distribution over physically plausible 3D structures, with calibrated uncertainty and forward-projection checks, rather than an unjustified single reconstruction.

The project uses IllustrisTNG simulation data as a controlled research environment and aims to build a reproducible pipeline that can later be evaluated against instrument-aware synthetic observations and suitable real observations.

- Repository: https://github.com/mtabedi1390-design/GALFOLD
- Research overview and visual atlas: https://github.com/mtabedi1390-design/GALFOLD/tree/main
- Current software-development branch: https://github.com/mtabedi1390-design/GALFOLD/tree/codex/agent-foundation

## Exact support requested

GALFOLD is seeking **up to USD 5,000 equivalent in non-cash AI model/API and coding-agent credits** for a controlled 90-day development and research pilot.

The requested support is intended for:

1. **LLM API credits** for scientific reasoning, research synthesis, architecture analysis, coding assistance, and technical documentation.
2. **Coding-agent execution credits** (for example, agent work units, usage credits, or equivalent hosted coding-agent capacity) for bounded implementation, test writing, repository maintenance, and code review tasks.
3. **Multi-model inference credits** that allow independent models to critique assumptions, review code, compare explanations, and identify inconsistencies.

A smaller initial allocation is useful. The amount above is a requested support ceiling, **not a claim that measured consumption already equals USD 5,000**. Usage will be benchmarked, metered, and reported before any request for expansion.

Credits are acceptable in the provider's native unit (API dollars, tokens, agent work units, or usage balance). They do not need to be convertible to cash. Provider-specific restrictions, expiration dates, model availability, and regional eligibility will be respected.

## Why model and agent credits are the bottleneck

The project requires repeated, independent cycles of:

- scientific literature and method comparison;
- implementation of simulation-data adapters and reproducible preprocessing;
- writing and strengthening analytical and regression tests;
- independent review of units, coordinate frames, mass accounting, data leakage, numerical stability, and physical assumptions;
- documentation of failures, limitations, and reproducible results.

A single model session is not sufficient for high-confidence scientific software development. We want to compare and cross-check outputs from different models and use coding agents for bounded repository tasks, with tests and human approval controlling changes.

The primary bottleneck addressed by this request is **access to capable models and sustained agent execution**, not GPU availability. GALFOLD is not asking this program to fund model training on GPUs.

## Current evidence and maturity

The repository and its development branches document the following:

- A canonical IllustrisTNG TNG50-1 reference case has been identified: snapshot 99, subhalo 503987.
- The reference stellar sample contains 1,073,719 genuine PartType4 particles; the documented physical stellar mass is approximately 6.1313 × 10^10 solar masses and the half-mass radius is approximately 3.2259 kpc.
- Multi-scale Cloud-in-Cell mass fields and explicit particle/mass accounting have been developed and documented.
- The Phase 0.3 ellipsoidal-estimator comparison has a documented 24/24 passing synthetic regression suite on its development branch. This is synthetic software validation, not proof of validity on canonical production data.
- The Phase 1 development branch records a 100,000-particle synthetic Plummer projection pilot and 40 passing local synthetic tests as of the project status note dated 2026-12-09. These are local synthetic checks, not a production TNG run or a trained reconstruction model.

Evidence and limitations:

- [Current project status (development branch)](https://github.com/mtabedi1390-design/GALFOLD/blob/codex/agent-foundation/docs/CURRENT_PROJECT_STATUS.md)
- [Project agent instructions](https://github.com/mtabedi1390-design/GALFOLD/blob/codex/agent-foundation/AGENTS.md)
- [Phase 0.3 estimator methodology](https://github.com/mtabedi1390-design/GALFOLD/blob/phase-0.3/ellipsoidal-comparison/docs/methodology/ellipsoidal-estimator-comparison.md)

The end-to-end probabilistic 2D-to-3D model, instrument-aware observation synthesis, canonical TNG production validation, and validation against real telescope observations are **not yet complete**. The project will not present them as completed achievements.

## 90-day pilot deliverables

Subject to the provider's credit format and the approved scope, the pilot will target:

1. A reproducible, tested data and projection pipeline with explicit provenance, units, coordinate conventions, and accounting.
2. A documented evaluation protocol that prevents galaxy-level data leakage.
3. Bounded coding-agent tasks with tests, review records, and traceable commits.
4. Independent model-assisted reviews of selected scientific and engineering decisions, with disagreements and unresolved assumptions recorded.
5. A public progress report describing work completed, test evidence, resource use, failures, and remaining limitations.

The pilot will prioritize work that can be completed and evaluated without claiming that a production neural reconstruction system already exists.

## Responsible use and cost controls

- No API keys, credentials, private prompts, or access tokens will be committed to the repository.
- Each agent task will have a bounded objective, file scope, and acceptance criteria.
- Code changes will require tests and human review before integration.
- Scientific claims will require inspectable evidence; model-generated explanations will not be treated as scientific validation.
- Independent reviewer tasks will be separated from implementation tasks where practical.
- Expensive reasoning models will be reserved for difficult scientific and architectural questions; lower-cost models will handle routine transformations and summaries.
- Usage will be logged by provider, model, task, agent session, token or work-unit consumption, and accepted outcome. Secrets and private provider payloads will not be logged.
- Raw simulation data and large derived HDF5 products will remain outside Git.
- No agent will be authorized to merge to the protected/default branch, spend beyond a provider budget, or perform external actions without human approval.

## Preferred support structure

The project can work with any of the following:

- direct API credit grants;
- coding-agent work-unit or usage-credit grants;
- a multi-model platform credit balance;
- a research/open-source sponsorship that can be used specifically for model inference and agent execution.

A provider does not need to offer every model category. Credits for one suitable model family or one coding agent are useful. Multi-provider support is welcome but not required.

## Independence and transparency

GALFOLD is an independent research project. No university, laboratory, company, or funding partner is represented as a formal affiliate unless a separate agreement exists.

The project is seeking in-kind technical credits, not investment. Any proposed exclusivity, intellectual-property transfer, or commercial obligation would be evaluated separately and is not assumed by this request.

Support does not confer scientific endorsement. Funders will be acknowledged where appropriate and permitted by their terms. Any public release of original code will follow a license decision by the repository owner; third-party simulation data, NASA/TNG media, and other external assets remain subject to their own terms.

## Contact

Use the repository owner's public GitHub profile or the repository's issue tracker to initiate contact. Do not post API keys, account details, or private application materials in public issues.
