#!/bin/bash
# T-PRIME on the InH classes (32), trained on the source library at native sample rates + AWGN, with and without
# channel augmentation (CMAT) from the measured InH sounding channels. Hyperparameters match the HCRO/POWDER runs.
#   inh_baseline     no channels
#   inh_noaug        no channels and no AWGN: clean synthetic windows only (as the HCRO noaug run)
#   inh_cmat         all 13 runs' channels, --chan_mapping physical (per-window native-rate mapping)
#   inh_cmat_foldX   channels from the fold-X runs only (tested on the fold-Y runs), physical mapping
#   inh_cmat_foldY   channels from the fold-Y runs only (tested on the fold-X runs), physical mapping
#   inh_cmat_fft     all channels, CMAT's original apply_channel_via_fft (assumes 30.72 MS/s windows)
#   inh_phase        ablation: flat channels with a random phase (data/INH_FLAT_PHASE), physical mapping
# Env overrides: EPOCHS, PATIENCE, MIN_DELTA, WORKERS, SNR_MIN, SNR_MAX, RUNS (subset of the names above).
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/inh_cmat
cd /home/sat3737/t-prime-ext/TPrime_transformer   # training code: t-prime-ext, branch hcro
PY=/home/sat3737/venvs/tprime/bin/python
RAW=$EXP/data/INH_SYNTH
CH=/mnt/hdd/CMAT_channels/InH      # measured channel library (README inside); = inh_common.CHANNELS
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-15}
MIN_DELTA=${MIN_DELTA:-0.01}
WORKERS=${WORKERS:-7}
SNR_MIN=${SNR_MIN:-0}
SNR_MAX=${SNR_MAX:-30}
RUNS=${RUNS:-"inh_baseline inh_noaug inh_phase inh_cmat inh_cmat_foldX inh_cmat_foldY inh_cmat_fft"}
CLASSES="5G-NR-DL LTE-DL Bluetooth WiFi-802.11g WiFi-802.11n-HT-Mixed WiFi-802.11ax-HE-SU WiFi-802.11b LoRa NB-IoT \
Zigbee-802.15.4-OQPSK ATSC-8VSB FHFM-Generic OFDM-Generic BPSK QPSK 8PSK PAM4 QAM16 QAM64 CPFSK GFSK DSB-AM SSB-AM WBFM \
CW Costas FH-CW LFM-Single LFM-Repeated Phase-Coded-Binary Polyphase-Coded Pulsed-CW"   # = inh_common.CLASSES
mkdir -p $EXP/logs $EXP/checkpoints

AWGN="--use_sota --sota_type=awgn --awgn_snr_min=$SNR_MIN --awgn_snr_max=$SNR_MAX"
run() {  # run <tag> <channel dir> <noise args> [extra args...]
  $PY -u TPrime_transformer_train.py --wchannel=None --use-gpu --Layers=6 --Epochs=$EPOCHS --Learning_rate=0.0002 \
    --Batch_size=122 --Slice_length=64 --Sequence_length=16 --Positional_encoder=True $3 \
    --raw_path=$RAW --dataset_ratio=1.0 --channel_path=$2 \
    --patience=$PATIENCE --min_delta=$MIN_DELTA --loader_workers=$WORKERS \
    --protocols $CLASSES --postfix=$1 --cp_path=$EXP/checkpoints/$1 ${@:4} > $EXP/logs/$1.log 2>&1
}
for r in $RUNS; do
  case $r in
    inh_baseline)   run $r $CH/all "$AWGN" & ;;
    inh_noaug)      run $r $CH/all --no_noise & ;;
    inh_cmat)       run $r $CH/all "$AWGN" --use_channel_aug --chan_mapping physical & ;;
    inh_cmat_foldX) run $r $CH/fold_X "$AWGN" --use_channel_aug --chan_mapping physical & ;;
    inh_cmat_foldY) run $r $CH/fold_Y "$AWGN" --use_channel_aug --chan_mapping physical & ;;
    inh_cmat_fft)   run $r $CH/all "$AWGN" --use_channel_aug --chan_mapping cmat & ;;
    inh_phase)      run $r $EXP/data/INH_FLAT_PHASE "$AWGN" --use_channel_aug --chan_mapping physical & ;;
  esac
done
wait
echo "TRAINING DONE $(date)"
