#!/bin/bash
# Baseline T-PRIME (synthetic + AWGN) vs CMAT T-PRIME (synthetic + measured POWDER channels + AWGN).
# Same hyperparameters as the HCRO "final" runs (t-prime-ext/cmat_hcro, ssmfix_baseline / ssmfix_shiftfix_cmat);
# the only difference between the two runs of a pair is --use_channel_aug.
# Trains two pairs in parallel: AWGN 5-30 dB (HCRO setting) and AWGN -10-30 dB (POWDER captures are low-SNR).
# PAIRS=phys adds CMAT with --chan_mapping physical at both SNR ranges: the measured 15 kHz channel is sampled at
# the window's own 30 kHz bins instead of being stretched 2x in frequency by apply_channel_via_fft.
# Env overrides: EPOCHS, PATIENCE, MIN_DELTA, WORKERS, PAIRS (subset of "hcro lowsnr phys").
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/powder_cmat
cd /home/sat3737/t-prime-ext/TPrime_transformer   # training code: t-prime-ext, branch hcro (shift-fixed CMAT)
PY=/home/sat3737/venvs/tprime/bin/python
RAW=$EXP/data/POWDER_SYNTH          # links to t-prime-ext/data/HCRO_SYNTH_v2 (site-independent synthetic crops)
CHANS=$EXP/data/POWDER_CHANNELS/train
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-15}
MIN_DELTA=${MIN_DELTA:-0.01}
WORKERS=${WORKERS:-8}
PAIRS=${PAIRS:-"hcro lowsnr"}
mkdir -p $EXP/logs $EXP/checkpoints

run() {  # run <tag> <snr_min> <snr_max> [extra args...]
  $PY -u TPrime_transformer_train.py --wchannel=None --use-gpu --Layers=6 --Epochs=$EPOCHS --Learning_rate=0.0002 \
    --Batch_size=122 --Slice_length=64 --Sequence_length=16 --Positional_encoder=True --use_sota --sota_type=awgn \
    --awgn_snr_min=$2 --awgn_snr_max=$3 --raw_path=$RAW --dataset_ratio=1.0 --channel_path=$CHANS \
    --patience=$PATIENCE --min_delta=$MIN_DELTA --loader_workers=$WORKERS \
    --protocols 5GNR LoRa Nbiot OFDM ssm Zigbee --postfix=$1 --cp_path=$EXP/checkpoints/$1 ${@:4} > $EXP/logs/$1.log 2>&1
}
for p in $PAIRS; do
  case $p in
    hcro)   run powder_baseline 5 30 & run powder_cmat 5 30 --use_channel_aug & ;;
    lowsnr) run powder_lowsnr_baseline -10 30 & run powder_lowsnr_cmat -10 30 --use_channel_aug & ;;
    phys)   run powder_cmatphys 5 30 --use_channel_aug --chan_mapping physical &
            run powder_lowsnr_cmatphys -10 30 --use_channel_aug --chan_mapping physical & ;;
  esac
done
wait
echo "TRAINING DONE $(date)"
