#!/bin/bash
# Wait for the noise-class training runs (train.sh), mark the transmitter-silent observations of the signal windows,
# evaluate every model on every test set with per-observation labels, and rebuild the noise-class figures and tables of
# the report packet (experiments/report_figures).
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/noise_class
PY=/home/sat3737/venvs/tprime/bin/python
cd $EXP
# anchor on the python binary: an unanchored pattern also matches this shell's own command line
while pgrep -f '^/home/sat3737/venvs/tprime/bin/python -u TPrime_transformer_train.py .*--postfix=nz_' >/dev/null; do sleep 60; done
echo "training finished $(date)"
# transmitter-on share of every signal observation: eval_nz.py labels the silent ones noise, and the packet loader reads it
$PY active_fraction.py || { echo "ACTIVE FRACTION FAILED"; exit 1; }
# nothing left over from an evaluation of unfinished checkpoints
rm -f results/results.json results/test_meta.npz results/preds_*.npz results/preds32_*.npz
$PY eval_nz.py || { echo "EVAL FAILED"; exit 1; }
cd $EXP/../report_figures/src
$PY make_figures.py --only noise_class || { echo "FIGURES FAILED"; exit 1; }
$PY make_tables.py --only noise_class || { echo "TABLES FAILED"; exit 1; }
echo "PIPELINE DONE $(date)"
