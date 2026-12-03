"""Measure real HealthLens model usage on synthetic sample conversations.

Run from the project root: .venv\Scripts\python.exe scripts\benchmark_gemini.py
Override model only for this process: --model gemini-3.6-flash
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler


class Usage(BaseCallbackHandler):
    def __init__(self):
        self.calls = []
        self.errors = 0

    def on_llm_end(self, response, **kwargs):
        for generation_group in response.generations:
            for generation in generation_group:
                message = getattr(generation, 'message', None)
                if message is None:
                    continue
                usage = message.usage_metadata or {}
                metadata = message.response_metadata or {}
                self.calls.append({
                    'model': metadata.get('model_name') or 'unknown',
                    'input_tokens': usage.get('input_tokens', 0),
                    'output_tokens': usage.get('output_tokens', 0),
                    'thinking_tokens': usage.get('output_token_details', {}).get('reasoning', 0),
                    'usage_reported': bool(usage),
                })

    def on_llm_error(self, error, **kwargs):
        self.errors += 1


QUESTIONS = [
    ('overview', 'What is in this dataset? Summarize its size, columns, and missing values.'),
    ('histogram', 'Make a histogram of sleep hours. How many records were excluded because sleep is missing?'),
    ('followup', 'Can you explain the graph and its missing records in more detail?'),
    ('relationship', 'What is the relationship between age and systolic blood pressure? Show a chart and explain the limitations.'),
    ('multivariable', 'Calculate Pearson correlations among age_years, bmi_kg_m2, systolic_bp_mmhg, and fasting_glucose_mg_dl. Show a heatmap and complete-pair counts.'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('gemini-3.5-flash-lite', 'gemini-3.6-flash'),
                        help='Temporary model override; does not change HealthLens configuration.')
    parser.add_argument('--limit', type=int, default=5, choices=range(1, 6), metavar='1..5')
    parser.add_argument('--start', type=int, default=0, choices=range(5), metavar='0..4')
    args = parser.parse_args()
    load_dotenv(ROOT / '.env')
    os.environ['LLM_PROVIDER'] = 'gemini'
    if args.model:
        os.environ['GEMINI_MODEL'] = args.model
    from core.education import build_graph
    from core.models import model_name
    from core.storage import Workspace
    from core.tools import ToolContext

    frame = pd.read_csv(ROOT / 'data' / 'health_lens_test_dataset.csv')
    prices = {
        'gemini-3.5-flash-lite': (0.30, 2.50),
        'gemini-3.6-flash': (0.75, 3.75),  # Standard paid pricing through 2026-12-31.
    }
    rows = []
    with tempfile.TemporaryDirectory(prefix='healthlens-benchmark-') as folder:
        workspace = Workspace(secrets.token_urlsafe(24), root=folder, remote='')
        try:
            graph = build_graph(checkpointer=workspace.checkpointer)
            dataset_id = 'synthetic-benchmark'
            for label, question in QUESTIONS[args.start:args.start + args.limit]:
                # Keep the histogram and its follow-up in one conversation.
                chat_id = 'histogram-thread' if label in ('histogram', 'followup') else label
                usage = Usage()
                config = {'configurable': {'thread_id': dataset_id + ':' + chat_id},
                          'recursion_limit': 24, 'callbacks': [usage]}
                started = time.monotonic()
                failure = ''
                try:
                    state = graph.invoke({'question': question, 'dataset_id': dataset_id},
                                         config=config, context=ToolContext(frame, workspace, dataset_id, chat_id))
                    partial = state['result']['partial']
                    trace = state.get('trace', [])
                except Exception as exc:
                    partial, trace = True, []
                    failure = type(exc).__name__
                input_tokens = sum(call['input_tokens'] for call in usage.calls)
                output_tokens = sum(call['output_tokens'] for call in usage.calls)
                priced = [call for call in usage.calls if call['model'] in prices and call['usage_reported']]
                cost = sum((call['input_tokens'] * prices[call['model']][0]
                            + call['output_tokens'] * prices[call['model']][1]) / 1_000_000 for call in priced)
                row = {'scenario': label, 'requested_model': model_name(),
                       'actual_models': sorted(set(call['model'] for call in usage.calls)),
                       'calls': len(usage.calls), 'input_tokens': input_tokens,
                       'output_tokens_including_thinking': output_tokens,
                       'thinking_tokens': sum(call['thinking_tokens'] for call in usage.calls),
                       'estimated_paid_usd': round(cost, 6), 'partial': partial,
                       'failed_calls': usage.errors, 'missing_usage': sum(not c['usage_reported'] for c in usage.calls),
                       'seconds': round(time.monotonic() - started, 1), 'failure': failure,
                       'workflow': trace}
                rows.append(row)
                print(json.dumps(row), flush=True)
        finally:
            workspace.close()
    complete = [row for row in rows if not row['partial'] and not row['missing_usage'] and not row['failed_calls']]
    print(json.dumps({'summary': {'complete_questions': len(complete), 'tested_questions': len(rows),
                               'mean_paid_usd_per_complete_question': round(sum(row['estimated_paid_usd'] for row in complete) / len(complete), 6) if complete else None,
                               'note': 'Free tier costs $0; estimates use paid standard token prices. Incomplete or unreported calls need separate review.'}}))


if __name__ == '__main__':
    main()
