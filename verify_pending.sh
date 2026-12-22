#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MPLBACKEND=Agg
python -m scripts.build_notebook
python -m scripts.make_stages
python -m unittest -v tests.test_calibration tests.test_live_eval tests.test_laptop tests.test_fetch
python -m unittest -v tests.test_audit tests.test_public tests.test_temper tests.test_workflow \
    tests.test_ingest tests.test_passk tests.test_docs tests.test_dates tests.test_stages \
    tests.test_reward_audit tests.test_verify_v2 tests.test_sources tests.test_links \
    tests.test_matched_report tests.test_profile_training tests.test_successes
python verify_v2.py
python -m analysis.verify_comparison | cmp - study/matched/independent.json
python -m analysis.passk | cmp - logs/pilot-passk.json
python -m evaluation.live_dates --check | cmp - logs/live-select.log
echo 'Pilot and date replays match.'
