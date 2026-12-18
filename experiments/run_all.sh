#!/usr/bin/env bash
# Runs the experiment suite in order. Every model is read from the local cache (offline).
# Usage: bash experiments/run_all.sh [stage ...]    stages: e1 e2 e3q e3 e4 e5 e1b figs
set -e
cd "$(dirname "$0")/scripts"
PY=../../.venv/Scripts/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONWARNINGS=ignore
STAGES=${@:-e1 e2 e3 e4 e5 e1b figs}
for s in $STAGES; do
  echo "=== $s start $(date +%T)"
  case $s in
    e1)  $PY -u exp1_captioning.py        > ../logs/exp1_captioning.log 2>&1 ;;
    e2)  $PY -u exp2_grounding.py         > ../logs/exp2_grounding.log 2>&1 ;;
    e3q) $PY -u exp3_narrative.py --quick > ../logs/exp3_narrative_quick.log 2>&1 ;;
    e3)  $PY -u exp3_narrative.py         > ../logs/exp3_narrative.log 2>&1 ;;
    e3x) $PY -u exp3_narrative.py --extra > ../logs/exp3_narrative_extra.log 2>&1 ;;
    e4)  $PY -u exp4_tts.py               > ../logs/exp4_tts.log 2>&1 ;;
    e4b) $PY -u exp4b_tts_rtf.py          > ../logs/exp4b_tts_rtf.log 2>&1 ;;
    e5)  $PY -u exp5_e2e.py               > ../logs/exp5_e2e.log 2>&1 ;;
    e1b) $PY -u exp1b_caption_latency.py  > ../logs/exp1b_caption_latency.log 2>&1 ;;
    e3c) $PY -u exp3c_stats.py            > ../logs/exp3c_stats.log 2>&1 ;;
    figs) $PY -u make_figures.py          > ../logs/make_figures.log 2>&1 ;;
    tabs) $PY -u make_tables.py           > ../logs/make_tables.log 2>&1 ;;
  esac
  echo "=== $s done $(date +%T)"
done
