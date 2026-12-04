# HealthLens

A conversational teacher for tabular healthcare data. Upload CSV/XLSX, ask a question, learn from an explanation backed by computed evidence and an interactive ECharts visualization, then ask a follow-up.

## Architecture

The primary path is **LangChain tools + LangGraph + a selectable Groq/Gemini chat model**. PandasAI is retained as an optional backend; it does not handle the default educational conversation.

```mermaid
graph LR
  START --> understand_question
  understand_question -->|clear relationship or distribution| calculate_evidence
  understand_question -->|other question| tutor
  tutor -->|tool calls| calculate_evidence
  calculate_evidence --> tutor
  tutor -->|answer or failure| verify_explanation
  verify_explanation --> respond --> END
```

- `core/education.py`: shared conversation state, bounded tool rounds, teaching prompt, evidence checks and graceful fallback.
- `core/teaching_tools.py`: typed LangChain tools; ToolRuntime injects the dataset and ToolNode executes requests.
- `core/analytics.py`: deterministic relationship statistics, missing-value handling, distributions, comparisons and chart data.
- `core/models.py`: provider/model selection. Default hosted configuration is Groq GPT-OSS 120B; Gemini remains selectable.
- `core/grounding.py`: conservative checks for known unsupported claims, such as treating correlation as a per-hour effect. This is not a comprehensive factual validator.
- `core/query.py`: read-only DuckDB queries against the in-memory table `healthcare`, with external access disabled, a memory limit and a query deadline.
- `static/charts.js`: interactive ECharts built from calculated data, with tooltips, zoom and image download. No model-generated plotting code is executed on this path.
- `core/pandasai_workflow.py` and `core/analysis.py`: retained optional PandasAI/Docker path.

Plain, unfiltered relationships and distribution requests can go directly to a calculation tool, followed by one explanatory model call. Other questions use a model → tools → explanation flow. At most two tool rounds and three model calls are allowed. Provider retries are disabled and individual model requests are bounded. If the model fails after a calculation, the evidence and chart remain available with a calculation-based explanation. Certain failed grounding checks also use this explicit fallback.

Sign in with a login ID and password to access your saved chats and datasets across browsers. Each chat has its own analysis context. New chat opens the dataset picker. A browser with an existing guest workspace can carry it over when creating an account. Progress updates stream to the browser as NDJSON.

## Run locally

Use Python 3.11 while the optional PandasAI dependency remains installed.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
npm ci
npm run assets
Copy-Item .env.example .env
# Set GOOGLE_API_KEY and LLM_PROVIDER=gemini; GEMINI_MODEL defaults to gemini-3.5-flash-lite
.\start.ps1
```

Open http://127.0.0.1:5000. The default educational path does not require Docker. Select `ANALYSIS_BACKEND=pandasai` only to use the retained legacy backend, which requires Docker Desktop's Linux engine and the Gemini configuration used by its adapter. Never commit API keys or put them in browser code.

## Hosted deployment

Vercel serves the website and Node gateway. The Python backend runs in a persistent Vercel Sandbox. The gateway authenticates using Vercel OIDC and protects the backend with a server-only proxy secret. Keys stay in Vercel secret settings. The current sandbox name is `healthlens-education`.

Configure `LLM_PROVIDER`, `GROQ_API_KEY`, `GROQ_MODEL`, `GOOGLE_API_KEY`, `GEMINI_MODEL`, `APP_PROXY_SECRET`, `SESSION_SECRET`, and `HEALTHLENS_SANDBOX_NAME` on the server as appropriate. Changing `LLM_PROVIDER` and the corresponding model setting switches the chat provider without changing the graph.

To use Gemini 3.6 Flash later, set `GEMINI_MODEL=gemini-3.6-flash` in the environment and restart the backend. The same setting controls both the educational conversation and the optional PandasAI backend.

Hobby sandbox sessions last up to 45 minutes and resume on demand within account quotas. Cold resumes restart the Python service and restore account workspaces from private storage on demand. The deployment snapshot includes dependencies but not live process memory. On each GitHub-triggered Vercel build, an allowlisted bundle of Python source and the synthetic sample is embedded in the gateway. The gateway updates the persistent Sandbox when this bundle changes, installs changed requirements, and restarts the backend for the new deployment. `cloud/start.sh` checks the deployment revision before starting the backend. Keep API keys in Vercel environment variables; builds do not bundle `.env`.

### Changing the storage provider

Vercel Blob is the default. Set the gateway environment variable `HEALTHLENS_STORAGE_URL` to an HTTPS service that implements the same private key/value contract as `server/storage.mjs`: authenticated GET/POST via `X-HealthLens-Storage`, missing keys return 404, and writes may overwrite a key. An adapter can map those requests to S3 or Cloud Storage. The Python backend uses the same snapshot format with either provider.

To migrate, pause workspace writes, copy every workspace manifest and the chunks it references under the same logical keys, then change the endpoint and restart the backend. Verify account sign-in and an existing chat before retiring the previous storage. Keep the session signing secret stable to preserve existing sessions.

## Scope and limits

- Education and descriptive exploration, not treatment decisions. Model prose still requires review; evidence checks are not a guarantee of correctness.
- CSV/XLSX, first Excel worksheet, up to 100,000 rows and 150 columns. File limit: 10 MB locally, 4 MB hosted.
- The built-in sample is synthetic health-tracking data with 180 records and 17 fields; it includes intentional missing values for analysis practice. See `docs/health-lens-test-prompts.md` for a graduated prompt set.
- Missing/nonfinite pairs are excluded explicitly; no automatic imputation. Relationship plots show at most 2,000 points, with statistics computed over all complete pairs.
- Numeric pie charts use labeled equal-width bins, not clinical thresholds. Table previews/exports include at most 200 rows.
- A local SQLite workspace holds account credentials (password hashes), datasets and chat checkpoints. On Vercel, private object storage holds portable SQLite snapshots.
- Model requests include schema and computed summaries; query result previews may include dataset values. Use public or synthetic teaching datasets for this prototype.
- Groq and Gemini both have request/token quotas. One question can require multiple model requests; no automatic paid-provider fallback is configured.

## Verify

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe tests\browser_check.py
# Opt-in live API test, using synthetic data:
.venv\Scripts\python.exe tests\live_education.py
```

Tests cover the exact heart-rate/sleep relationship question, follow-up state, counted age pies, missing/nonfinite data, bounded tool loops, timeout fallbacks, grounding failures, uploads, isolation and streaming. Browser tests use a simulated model with real calculations and check interactive scatter/pie charts, refresh memory, sanitized Markdown and mobile layout. The retained PandasAI adapter has its own mocked-provider contract test. Live tests are explicitly separate from deterministic tests.

## Documentation consulted

- [LangGraph quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- [LangChain tools and ToolRuntime](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Groq integration](https://docs.langchain.com/oss/python/integrations/chat/groq)
- [LangChain Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)
- [Groq models](https://console.groq.com/docs/models) and [limits](https://console.groq.com/docs/rate-limits)
- [PandasAI Agent](https://docs.pandas-ai.com/v3/agent)
- [Vercel Sandbox](https://vercel.com/docs/sandbox)

## Account and chat rollout

This release adds login ID and password, account-scoped chat history, a dataset picker for every new chat, and Stop for streamed answers. Existing guest chats can move to a new account created from the same browser. Google sign-in and alternate storage adapters are future integrations.

Run `npm run build` and `python -m unittest discover -s tests -v` before deploying. After deployment, verify sign-in from a separate browser session, restore a saved chat, start a new chat and confirm the dataset picker appears, then stop an answer. Keep the existing production session signing secret and private storage configuration so current browser sessions can still be recognized.

Release verification (2026-12-04): The production build and all 41 backend tests passed. The local browser check did not complete. Production deploys from GitHub's `main` branch.


## Interface design references

- [Frontend Design skill](https://github.com/anthropics/skills/blob/main/skills/frontend-design/SKILL.md) for planning and critiquing interface changes.
- [GOV.UK button groups](https://design-system.service.gov.uk/components/button/#button-group) for grouping related actions and distinguishing the primary action.

For HealthLens, check desktop and narrow layouts before publishing a visual change. Keep paired actions aligned with matching dimensions and use fill or outline to distinguish priority. Scope overrides to the affected component so shared styles do not change other screens.
