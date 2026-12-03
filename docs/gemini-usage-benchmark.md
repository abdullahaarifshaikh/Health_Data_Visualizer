# HealthLens Gemini usage benchmark — 3 December 2026

This is a small **local measurement**, using the synthetic 180-row, 17-column HealthLens sample. It measures the entire educational LangGraph question workflow, including planning, tool selection, and answer generation. The requests used the new project API key configured locally, without storing that key in this report. Results can vary with question wording, dataset schema, conversation length, model behavior, and service availability.

## Observed 3.5 Flash Lite usage

| Question type | Gemini calls | Input tokens | Output tokens, including thinking | Estimated paid cost (USD) | Completed? |
| :-- | --: | --: | --: | --: | :-- |
| Dataset overview | 3 | 6,640 | 283 | $0.002700 | Yes |
| Sleep histogram | 3 | 4,063 | 267 | $0.001886 | Yes |
| Follow-up on that histogram | 2 | 2,792 | 239 | $0.001435 | Yes |
| Age–blood-pressure relationship | 3 | 4,846 | 371 | $0.002381 | Yes |
| Four-variable correlation heatmap | 4 | 7,613 | 597 | $0.003776 | Yes |
| **Total** | **15** | **25,954** | **1,757** | **$0.012178** | **5/5** |

The histogram and follow-up share a conversation; together they cost an estimated **$0.003321** on paid standard pricing. The five-question mix averages about **$0.00244 per question**. At exactly that mix and length, 1,000 questions would cost approximately **$2.44**, or 10,000 approximately **$24.36**. These are model API charges only, excluding hosting, storage, taxes and any other services. Longer conversations can cost more because earlier turns enter later prompts. The five questions above are not all one five-turn conversation.

The current [standard paid price](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) for Gemini 3.5 Flash Lite is $0.30 per million input tokens plus $2.50 per million output tokens, including thinking tokens. Thus:

`question_cost_usd = (input_tokens * 0.30 + output_tokens * 2.50) / 1,000,000`

For a proposed workload, estimate `number_of_conversations * questions_per_conversation * cost_per_question`, but **benchmark complete multi-turn conversations** before using that estimate for a budget. Use the median and 90th-percentile conversation cost, not just the average. For planning, multiply an observed monthly estimate by a margin (for example 1.5–2×) and monitor [AI Studio Usage](https://aistudio.google.com/usage) against actual charges. If on the free tier, eligible calls have $0 token charges but remain subject to request and token rate limits; the paid estimate applies if billing is enabled. Rate limits apply per project, not per key.

## 3.6 Flash comparison

Two attempted 3.6 Flash questions (overview and histogram) each failed on the first model call with HTTP 503, reported by Google as temporary high demand. **No successful 3.6 Flash token or cost sample is available.** These failures are not zero-cost successful questions; the benchmark leaves their estimated cost at zero because the provider reported no token usage. Retry later to compare cost, completion rate, answer correctness, and latency using the same question mix. [Current pricing](https://aistudio.google.com/docs/pricing#gemini-3.6-flash) lists $0.75 per million input and $3.75 per million output tokens through 31 December 2026, with higher prices scheduled from 1 January 2027. A pricing-only comparison with the same tokens is not a model benchmark, because the two models may use different numbers of tokens and produce different results.

## Repeat the benchmark

From the project root, with the local `.env` configured:

```powershell
.venv\Scripts\python.exe scripts\benchmark_gemini.py
.venv\Scripts\python.exe scripts\benchmark_gemini.py --model gemini-3.6-flash
```

The runner prints one JSON record per question and a summary. It does not edit `.env` or the running application. The histogram and its follow-up use the same checkpointed chat; the other questions start fresh chats. It records the **actual** response model and every successful LLM call's reported usage, including reasoning tokens within output. It marks partial answers, errors, and missing usage separately; do not count those as normal completed questions. The price table is a snapshot, so update it if Google changes prices. Ask the same test suite repeatedly across several days and score answer quality with the evidence and charts in addition to token cost.

For a professor-facing workload forecast, record the expected users, conversations per user per month, and questions per conversation. A realistic 20–30 conversation test set with different follow-up lengths will give a better median and 90th-percentile estimate than this five-question pilot.
