# Mission: Build GALFOLD Model Mesh for Codex

## Objective
Build a secure, local, multi-provider model gateway for GALFOLD. Codex remains the primary coding agent. It must be able to call external provider models as specialist/reviewer tools through a local stdio MCP server, without placing API secrets in the repository, prompts, logs, shell history, or Codex TOML configuration.

This is an implementation task, not a proposal. Inspect the repository and current Codex/agent infrastructure first, then implement the smallest complete, testable version. Preserve existing project conventions and avoid unrelated refactors.

## Critical protocol constraint
Current Codex custom model providers use the OpenAI Responses API (`wire_api = "responses"`). Do not configure a provider that only exposes Chat Completions as a direct Codex `model_provider`. Instead, call those upstream APIs behind MCP tools. The MCP server is a tool interface; it is not a replacement for Codex's own model protocol.

## Known provider accounts to support
Implement adapters for these providers, but do not assume their keys or account quotas are currently valid:

| Provider ID | OpenAI-compatible API base URL | Notes |
|---|---|---|
| `cerebras` | `https://api.cerebras.ai/v1` | Chat Completions API. |
| `chutes` | `https://llm.chutes.ai/v1` | Chat Completions API. |
| `cloudflare` | `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1` | Requires Cloudflare Account ID and an API token with Workers AI permissions. |
| `google_ai_studio` | `https://generativelanguage.googleapis.com/v1beta/openai/` | Gemini API's OpenAI-compatible Chat Completions endpoint. |
| `sambanova` | `https://api.sambanova.ai/v1` | Check the account's currently available model list. |
| `zai` | `https://api.z.ai/api/paas/v4` | Use the account's currently available model list. |
| `sensenova_international` | `https://token.sensenova.ai/v1` | International SenseNova account from `platform.sensenova.ai`; OpenAI-compatible Chat Completions. Start with model `sensenova-6.8-flash-lite`, then verify availability against the account. |

Treat endpoints and model catalogs as provider configuration, not as proof that a key is active. Verify current provider documentation before changing an endpoint. Never invent model IDs. Prefer querying each provider's `/models` endpoint; if unsupported, require an explicitly configured model ID and report that discovery is unavailable.

### SenseNova region-specific credential handling
- The user's known SenseNova credential was created through the **international** portal `https://platform.sensenova.ai/`; pair it with `https://token.sensenova.ai/v1` only.
- Do not send this credential to OpenRouter and do not pair it with the mainland-China endpoint `https://token.sensenova.cn/v1`.
- Treat mainland China SenseNova as a separate provider configuration/credential (`sensenova_cn`) only if the user later supplies such a credential.
- The SenseNova OpenAI-compatible chat endpoint is `/chat/completions`; the default documented model in the current SenseNova integration guide is `sensenova-6.8-flash-lite`. Confirm the model is enabled for this account before marking it usable.
- Reference used for this adapter: `https://github.com/OpenSenseNova/SenseNova-Skills/blob/main/INSTALL.md` (international base URL and model); `https://github.com/OpenSenseNova/SenseNova6.8/blob/main/API.md` (OpenAI SDK / Chat Completions usage). Re-check these references during implementation because model availability can change.

## Security requirements — non-negotiable
1. Never ask the user to paste API keys into ChatGPT, Codex prompts, GitHub issues, or source files.
2. Store provider secrets in Windows Credential Manager through Python `keyring` (or another documented OS credential store if the repository already has a secure abstraction). Do not persist secrets in `.env`, JSON, YAML, TOML, source code, task files, logs, test fixtures, or Git.
3. Implement an interactive setup command using hidden input (`getpass`) that can add, replace, or delete each provider credential. Store Cloudflare Account ID separately from its token; Account ID is not a secret but must not be confused with the token.
4. Never print, return, or log secret values. Status output may say only `configured`, `missing`, or `invalid` plus a redacted error category.
5. Add secret-file and local state paths to `.gitignore` if any are needed. Scan the repository for accidental secrets before completion. Do not print discovered secret values.
6. Do not attempt to retrieve raw BYOK keys from OpenRouter. OpenRouter documents BYOK credentials as encrypted/write-only and they are not returned after creation. The user must enter a provider key they already securely retained or create a replacement in the provider's own dashboard.
7. Set bounded request timeouts, bounded output tokens, conservative concurrency, and explicit per-call cost/usage safeguards. Do not create unbounded agent loops.

## Implementation architecture
- Use a small Python package, preferably under `tools/ai_mesh/` unless the repository already has a more appropriate tools location.
- Expose a local MCP server over stdio, compatible with Codex `mcp_servers` configuration.
- Use async HTTP calls and a shared adapter abstraction, but preserve each provider's base URL, authentication header, and request peculiarities.
- Implement robust error handling for authentication failure, quota/rate limiting, unknown model, timeout, provider outage, and malformed response.
- Do not send one provider's key to another provider or route traffic through an unrelated service.
- Support Python 3.10+ unless the repository's current environment requires a different minimum.

## MCP tools to expose
1. `model_mesh_status`
   - Return configured provider IDs, missing provider IDs, and whether model discovery is supported.
   - Never reveal keys, account secrets, or full environment values.
2. `model_mesh_list_models(provider)`
   - Query the selected provider's model catalog when supported.
   - Return model IDs and only useful, source-provided metadata.
3. `model_mesh_call(provider, model, messages, max_tokens, temperature)`
   - Make one bounded Chat Completions request to the selected provider.
   - Validate message structure and parameter bounds.
   - Return assistant text, provider ID, model ID, timing, and usage metadata when the provider returns it.
   - Do not return hidden reasoning, credentials, or unrelated provider data.
4. `model_mesh_compare(question, providers_and_models, max_tokens_per_model)`
   - Run a small, bounded set of independent model reviews concurrently.
   - Return each result separately with provider/model labels; do not silently merge them into a false consensus.
   - Enforce a hard maximum number of parallel calls (default 3) and a hard token ceiling.

## GALFOLD-specific operating policy
- Use specialist models for bounded work: code review, test-plan critique, literature-search query drafting, unit/provenance checks, and independent review of scientific interpretations.
- Do not give specialist models unrestricted write access to the repository. They return recommendations or patches for the primary Codex agent to inspect.
- For scientific claims, ask for assumptions, equations/units, evidence, failure modes, and falsifiable tests. Mark unsupported claims as unverified.
- Do not let model consensus substitute for simulation validation, held-out-galaxy evaluation, or reproducibility checks.
- Do not use external model calls for secrets, private credentials, or sensitive user data.

## Codex MCP registration
After implementing and testing the server, add a stdio MCP entry to the user's Codex configuration using an absolute Windows path. Use the repository's selected Python interpreter or a project virtual environment. Do not overwrite existing Codex configuration; back it up and merge the new `[mcp_servers.galfold_model_mesh]` table safely. The command should launch the server in stdio mode and must not emit normal logs to stdout (MCP protocol owns stdout); send diagnostics to stderr.

Example shape (adapt paths and command to the actual implementation):

```toml
[mcp_servers.galfold_model_mesh]
command = "D:\\GALFOLD\\.venv\\Scripts\\python.exe"
args = ["D:\\GALFOLD\\tools\\ai_mesh\\server.py"]
cwd = "D:\\GALFOLD"
enabled = true
startup_timeout_sec = 20
tool_timeout_sec = 180
```

Do not copy provider keys into this TOML. Credential lookup must happen inside the MCP process via the OS credential store.

## Tests and acceptance criteria
Create unit tests using mocked HTTP responses; no real provider calls or credentials are required for the test suite.

Acceptance criteria:
- [ ] Each provider adapter builds the correct endpoint and auth headers without logging secrets, including the international SenseNova `.ai` endpoint.
- [ ] Missing credentials fail with a safe, actionable message.
- [ ] Authentication, rate-limit, timeout, malformed-response, and unknown-model cases are tested.
- [ ] MCP server starts over stdio and exposes all four tools.
- [ ] Parallel comparison obeys the configured concurrency and token limits.
- [ ] No API keys or secrets are present in Git-tracked files, test output, or logs.
- [ ] Existing GALFOLD tests continue to pass.
- [ ] Codex MCP configuration is merged without destroying existing settings and has a timestamped backup.
- [ ] Provide a concise README section explaining setup, key rotation, provider limitations, and how to invoke each tool from Codex.

## Execution protocol
1. Inspect `git status`, branch, repository structure, existing Codex instructions, existing MCP integrations, Python version, and test commands.
2. Produce a short implementation plan grounded in the actual repository.
3. Implement incrementally. Keep changes scoped and reviewable.
4. Run formatting, type/lint checks if configured, unit tests, and the existing full test suite.
5. Audit `git diff` and tracked files for secrets and unrelated modifications.
6. Do not claim live provider connectivity unless a key has been entered locally and a user-approved smoke test has succeeded. Unit tests with mocks are not proof of live connectivity.
7. At the end, report changed files, exact commands, test results, which providers are configured/missing, and any blockers. Never ask the user to paste secrets into the report.
