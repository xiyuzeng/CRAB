#!/bin/sh
# Run one paired GaC/CRAB SQuAD example from this package on the model server.
set -eu
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
BUDGET=${BUDGET:-5000}
MODELS=${MODELS:-0,1}
case "$BUDGET" in
  ''|*[!0-9]*) echo "BUDGET must be a positive integer" >&2; exit 2 ;;
esac
[ "$BUDGET" -gt 0 ] || { echo "BUDGET must be positive" >&2; exit 2; }

if [ ! -f models/model_info.json ]; then
  echo "Copy models/model_info.example.json to models/model_info.json and add your services." >&2
  exit 2
fi
if [ -z "${EMBEDDING_MODEL_DIR:-}" ] || [ ! -f "$EMBEDDING_MODEL_DIR/config.json" ]; then
  echo "Set EMBEDDING_MODEL_DIR to your local embedding model directory." >&2
  exit 2
fi

"$PYTHON" - "$MODELS" <<'PYCODE'
from models.config import load_models
import sys
import urllib.error
import urllib.request

models = load_models()
ids = [int(i) for i in sys.argv[1].split(',')]
if len(set(ids)) < 2 or any(i < 0 or i >= len(models) for i in ids):
    raise SystemExit("Set MODELS to at least two valid model indices from your configuration.")
for model_id in ids:
    info = models[model_id]
    url = info['model_url']
    url = url[0] if isinstance(url, list) else url
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/health', timeout=4) as response:
            if response.status != 200:
                raise RuntimeError(f'HTTP {response.status}')
    except (OSError, RuntimeError) as error:
        raise SystemExit(f'Model {model_id} failed its health check.')
print('Model services are reachable.')
PYCODE

OUTPUT=${OUTPUT:-experiments/results/demo_squad_gac.jsonl}
mkdir -p "$(dirname "$OUTPUT")"
"$PYTHON" -m experiments.run \
  --manifest examples/squad_one_question.jsonl \
  --output "$OUTPUT" \
  --methods gac,gac_fb \
  --groups "$MODELS" \
  --seeds 42 \
  --limit 1 \
  --budget "$BUDGET" \
  --score-threshold 1.0 \
  --prompt-style canonical \
  --thresholds examples/squad_calibrated_thresholds.json

echo "Saved: $OUTPUT and ${OUTPUT%.jsonl}.csv"
