#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=""
python build_notebook.py
python make_stages.py
python -m unittest -v test_calibration test_live_eval test_laptop test_fetch
python -m unittest -v test_audit test_public test_temper test_workflow test_ingest test_passk test_docs test_dates test_stages test_reward_audit test_interview test_links test_matched_report test_profile_training test_successes
python verify_comparison.py | cmp - study/matched/independent.json
python passk.py | cmp - logs/pilot-passk.json
python live_dates.py | cmp - logs/live-select.log
echo 'Pilot and date replays match.'
