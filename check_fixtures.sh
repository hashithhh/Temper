#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
python -m unittest -v test_links test_matched_report test_fetch test_ingest test_passk test_docs test_dates.Dates.test_boundary \
    test_live_eval.Live.test_complete test_live_eval.Live.test_stdio test_live_eval.Live.test_function
python verify_live_scores.py
python verify_comparison.py | cmp - study/matched/independent.json
