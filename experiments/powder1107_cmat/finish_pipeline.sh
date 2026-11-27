#!/bin/bash
# Wait for the POWDER 2026-11-07 training run, then evaluate every model on the three link sets and rebuild the
# cross-environment notebook (experiments/cross_env/compare_all.ipynb), whose power-sweep section reads these results.
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/powder1107_cmat
PY=/home/sat3737/venvs/tprime/bin
cd $EXP
# anchor on the python binary: an unanchored pattern also matches this shell's own command line
while pgrep -f '^/home/sat3737/venvs/tprime/bin/python -u TPrime_transformer_train.py .*--postfix=p1107_' >/dev/null; do sleep 60; done
echo "training finished $(date)"
$PY/python eval_1107.py --out results || { echo "EVAL FAILED"; exit 1; }
cd $EXP/../cross_env
$PY/python build_notebook.py || { echo "BUILD FAILED"; exit 1; }
$PY/jupyter nbconvert --to notebook --execute --inplace compare_all.ipynb || { echo "NOTEBOOK FAILED"; exit 1; }
echo "PIPELINE DONE $(date)"
