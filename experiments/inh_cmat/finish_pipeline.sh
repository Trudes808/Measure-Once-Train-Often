#!/bin/bash
# Wait for every InH training run, then evaluate all models and execute the comparison notebook.
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/inh_cmat
PY=/home/sat3737/venvs/tprime/bin
cd $EXP
# anchor on the python binary: an unanchored pattern also matches this shell's own command line
while pgrep -f '^/home/sat3737/venvs/tprime/bin/python -u TPrime_transformer_train.py .*--postfix=inh_' >/dev/null; do sleep 60; done
echo "training finished $(date)"
$PY/python eval_inh.py --models inh_baseline inh_noaug inh_phase inh_cmat inh_cmat_foldX inh_cmat_foldY inh_cmat_fft \
    --out results || { echo "EVAL FAILED"; exit 1; }
$PY/python build_notebook.py || { echo "BUILD FAILED"; exit 1; }
$PY/jupyter nbconvert --to notebook --execute --inplace compare_inh.ipynb || { echo "NOTEBOOK FAILED"; exit 1; }
echo "PIPELINE DONE $(date)"
