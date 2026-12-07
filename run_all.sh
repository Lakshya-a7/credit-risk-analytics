#!/usr/bin/env bash
# Reproduce every result in the README.
set -euo pipefail
cd "$(dirname "$0")"
python src/download_data.py
python src/train.py
python src/forecast.py
python src/explain.py          # add --llm to use the LLM (needs ANTHROPIC_API_KEY)
