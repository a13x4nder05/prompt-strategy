#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python_bin="${TENDER_SIGNALS_PYTHON:-python}"
if [[ -z "${TENDER_SIGNALS_PYTHON:-}" && -x .venv/bin/python ]]; then
  python_bin=.venv/bin/python
fi
if ! "$python_bin" -c 'import duckdb, joblib, yaml, sklearn, onnxruntime, tokenizers' >/dev/null 2>&1; then
  if [[ -d /tmp/tender-signals-deps && -d /tmp/prompt-strategy-cpv-deps ]]; then
    export PYTHONPATH="/tmp/tender-signals-deps:/tmp/prompt-strategy-cpv-deps${PYTHONPATH:+:$PYTHONPATH}"
  else
    printf 'Install second-iteration/requirements.txt in your Python environment first.\n' >&2
    exit 2
  fi
fi
export OPENBLAS_NUM_THREADS="${TENDER_SIGNALS_THREADS:-2}"
export OMP_NUM_THREADS="${TENDER_SIGNALS_THREADS:-2}"
exec "$python_bin" -u -m tender_signals.linked train --config config.yaml "$@"
