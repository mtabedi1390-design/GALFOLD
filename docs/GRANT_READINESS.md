# GALFOLD — AI Credits Grant Readiness Checklist

This checklist tracks grant/application readiness for **AI model API and coding-agent credits**. It does not treat GPU credits as a substitute for model or agent usage.

## Completed in this preparation branch

- [x] Dedicated support brief explaining the scientific project and exact type of credits requested.
- [x] Separate 90-day AI-agent usage and metering plan.
- [x] Explicit distinction between requested in-kind credits and cash, equity, or hardware.
- [x] Evidence-based project maturity statement with limitations.
- [x] Cost-control, review, data-protection, and scientific-safeguard commitments.
- [x] No provider endorsement, affiliation, or award is implied.

## Owner decisions required before external applications

- [ ] **Choose a software license.** The repository currently has no declared license. Some open-source credit programs require an OSI-approved license. The repository owner must decide whether to use MIT, Apache-2.0, or another suitable license. Do not add a license without the owner's explicit decision. Confirm that the chosen license applies only to original project code and does not purport to license TNG/NASA or other third-party material.
- [ ] Confirm the preferred public contact channel and whether a dedicated project email should be published.
- [ ] Confirm which applicant description is accurate for each application (independent researcher, student researcher, or an institutionally affiliated project). Do not claim an institutional affiliation without a real agreement.
- [ ] Confirm actual country of legal residence and operating location in each provider's application. Check country restrictions before applying; never use a false address or proxy identity.
- [ ] Approve the requested credit ceiling and any provider-specific terms.

## Evidence to attach or link

- [x] Public repository and research overview.
- [x] Canonical TNG50 reference case and documented numerical accounting in the project README.
- [x] Phase 0.3 synthetic-test evidence and methodology notes.
- [x] Dated Phase 1 development status with a local synthetic pilot and test results.
- [ ] Publish a concise, reproducible benchmark for representative LLM tasks and coding-agent tasks.
- [ ] Add a public CI result for the current funding-preparation branch and the active software-development branch.
- [ ] Add an example of a completed, reviewed agent task with tests and a commit reference.
- [ ] Add a provider-neutral usage ledger after the first metered pilot.

## Repository readiness gaps

1. **Default branch and development branch differ.** The public research overview is on main; the Python package and active agent/software foundation are on codex/agent-foundation. Keep the distinction explicit until the owner decides whether and when to merge the development foundation into main.
2. **No license is declared.** This is the main blocker for programs that require open-source eligibility.
3. **No measured model/agent budget exists yet.** The USD 5,000 target in the support brief is a requested ceiling, not an empirical cost estimate. Establish a measured baseline before making a detailed spend forecast.
4. **The autonomous multi-agent collective is not yet a verified production capability.** Describe the current agent instructions and planned four-role pilot accurately; do not claim self-organizing orchestration is already operational.
5. **Scientific production validation remains incomplete.** Synthetic software tests do not establish production validity on the canonical TNG data or real telescope observations.

## Application quality controls

Before submission, confirm that every application:

- requests model/API tokens or coding-agent usage credits explicitly;
- states which products and model families the credits may be spent on;
- explains the deliverables enabled by the requested credits;
- states the current research stage without overstating results;
- discloses the actual applicant age, legal residence, and institutional status where requested;
- complies with the provider's current eligibility, sanctions, age, and account terms;
- avoids promising publicity or exclusivity unless separately agreed.

## Updating this file

Record each application with its submission date, provider, exact credit type, requested amount, eligibility conditions, response, and any reporting requirements. Do not publish private application correspondence or account details.
