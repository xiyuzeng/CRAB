#!/bin/sh
# Offline package and dependency check. Does not call model services.
set -eu
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
"$PYTHON" - <<'PYCODE'
import json
from pathlib import Path
import numpy
import requests
import pandas
import pyarrow
import scipy
import sklearn
import torch
import transformers
import sentence_transformers
import langchain_huggingface
import openai
from models.model_app import MultiModelHandler
from experiments.run import read_unique
from utils.FFT_detector import DualWindowDetector
from utils.cra_branch import branch_priority

manifest = Path('examples/squad_one_question.jsonl')
rows = read_unique(manifest, lambda row: row['sample_id'])
thresholds = json.loads(Path('examples/squad_calibrated_thresholds.json').read_text())
assert len(rows) == 1 and rows[0]['source'] == 'squad'
assert thresholds['short_window'] == 10 and thresholds['long_window'] == 20
detector = DualWindowDetector(long_size=20, short_size=10,
                              var_thr=thresholds['variance'],
                              ac_thr=thresholds['autocorrelation'])
assert detector.update(0.5, 1)[0] is False
assert branch_priority([], 1)[0] is None
print('Offline package check passed. External model services were not tested.')
PYCODE
