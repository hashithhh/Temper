#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=""
python build_notebook.py
python make_stages.py
python -m unittest -v test_calibration test_live_eval test_laptop test_fetch
python -m unittest -v test_audit test_public test_temper test_workflow test_ingest test_passk test_docs test_dates test_stages
python passk.py | cmp - logs/pilot-passk.json
python live_dates.py | cmp - logs/live-select.log
echo 'Pilot and date replays match.'
