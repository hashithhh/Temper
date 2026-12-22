#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MPLBACKEND=Agg OMP_NUM_THREADS=2

# Fork the Linux sandbox before loading Torch or starting its worker threads.
python -m unittest -v tests.test_live_eval.Live.test_complete \
    tests.test_live_eval.Live.test_stdio tests.test_live_eval.Live.test_function
python -m unittest -v tests.test_links tests.test_matched_report tests.test_fetch \
    tests.test_ingest tests.test_passk tests.test_docs tests.test_dates.Dates.test_boundary \
    tests.test_sources tests.test_verify_v2
python -m unittest -v tests.test_temper
python verify_v2.py
python study/v2/robustness.py | cmp - study/v2/robustness.log
python study/v2/figure.py --check
python -I -S analysis/demo_v1.py | cmp - logs/local/ci/demo.log
python -m analysis.verify_live_scores | cmp - logs/v6-verify.json
python -m analysis.verify_comparison | cmp - study/matched/independent.json
echo 'v2 robustness, v1 demo, CPU scores and matched replay agree with saved outputs.'
