#!/bin/sh
# Execute real GaC and GaC+CRAB code paths with deterministic local mock responses.
set -eu
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
"$PYTHON" - <<'PYCODE'
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.run import read_unique, run
from models.model_app import MultiModelHandler

sample = read_unique('examples/squad_one_question.jsonl', lambda row: row['sample_id'])[0]
answer = str(sample['ground_truth'])
pieces = [r'\boxed{', answer, '}', '<end>']
prefixes = ['']
for piece in pieces[:-1]:
    prefixes.append(prefixes[-1] + piece)
next_piece = dict(zip(prefixes, pieces))
config = [
    {"id": str(i), "model_name": f"mock-{i}", "model_url": ["mock://offline"],
     "model_arch": "mock", "EOS": "<end>", "is_chat": False, "is_instruct": False}
    for i in range(2)
]


def make_handler():
    handler = MultiModelHandler.__new__(MultiModelHandler)
    handler.data = config
    handler.executor = ThreadPoolExecutor(max_workers=2)
    handler.call_template = lambda prompt, info: ''
    handler.call_tokenizer = lambda text, url: list(text)

    def fake_raw(index, text, info, options):
        token = next_piece.get(text, '<end>')
        return index, {'prediction_values': [[(token, 1.0)]],
                       'timings': {'predicted_n': 1, 'prompt_n': len(text)}}

    handler._call_app_raw = fake_raw
    return handler


output = Path('experiments/results/mock_squad_gac.jsonl')
thresholds = json.loads(Path('examples/squad_calibrated_thresholds.json').read_text())
count = run('examples/squad_one_question.jsonl', output,
            methods=('gac', 'gac_fb'), groups=((0, 1),), seeds=(42,),
            budget=64, thresholds=thresholds, limit=1,
            handler_factory=make_handler, score_threshold=1.0)
rows = read_unique(output, lambda row: row['run_id'])
assert count == 2 and {row['method'] for row in rows} == {'gac', 'gac_fb'}
assert all(row['result']['stop_reason'] == 'eos' for row in rows)
assert all(row['result']['model_completion_tokens'] > 0 for row in rows)
print('Mock GaC and GaC+CRAB completed. Saved:', output)
PYCODE
