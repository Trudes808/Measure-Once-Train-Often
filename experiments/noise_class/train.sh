#!/bin/bash
# 33-class T-PRIME models: the 32 waveform classes of the InH and POWDER experiments plus a noise class
# (data/SYNTH33, built by make_noise_sets.py). Each run mirrors the 32-class model named after the nz_ prefix, with the
# same hyperparameters, AWGN range (0-30 dB) and channel mapping; only the class list changes. The noise class never
# goes through the channel (--chan_aug_skip noise): receiver noise is added after the channel.
# Labels are per observation (--silent_label noise): a 1024-sample window gives two 544-sample observations, and one
# whose clean samples are all zero (a pulse gap of a low-duty waveform) is labelled noise. Its window still goes through
# the channel and gets its AWGN, so the model sees what a receiver sees between pulses. The first runs labelled such
# observations with their window's waveform; they are kept in v1_window_labels/.
#   nz_inh_noaug      Baseline: no AWGN, no channels                                  (mirrors inh_noaug)
#   nz_inh_baseline   Baseline + AWGN                                                 (mirrors inh_baseline)
#   nz_inh_cmat       CMAT + AWGN, InH channels                                       (mirrors inh_cmat)
#   nz_ota_cmat       CMAT + AWGN, POWDER 2026-10-09 channels, for the 2026-10-16 sets (mirrors ota_cmat)
#   nz_p1023_cmat     CMAT + AWGN, POWDER 2026-10-23 channels                         (mirrors p1023_cmat)
#   nz_p1107_cmat     CMAT + AWGN, POWDER 2026-11-07 channels                         (mirrors p1107_cmat)
# The two baselines serve every environment, as inh_noaug and inh_baseline do for the 32-class models.
# Env overrides: EPOCHS, PATIENCE, MIN_DELTA, WORKERS, RUNS (subset of the names above).
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/noise_class
cd /home/sat3737/t-prime-ext/TPrime_transformer   # training code: t-prime-ext, branch hcro
PY=/home/sat3737/venvs/tprime/bin/python
RAW=$EXP/data/SYNTH33
CH=/mnt/hdd/CMAT_channels          # measured channel libraries (README in each)
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-15}
MIN_DELTA=${MIN_DELTA:-0.01}
WORKERS=${WORKERS:-6}
RUNS=${RUNS:-"nz_inh_noaug nz_inh_baseline nz_inh_cmat nz_ota_cmat nz_p1023_cmat nz_p1107_cmat"}
CLASSES="5G-NR-DL LTE-DL Bluetooth WiFi-802.11g WiFi-802.11n-HT-Mixed WiFi-802.11ax-HE-SU WiFi-802.11b LoRa NB-IoT \
Zigbee-802.15.4-OQPSK ATSC-8VSB FHFM-Generic OFDM-Generic BPSK QPSK 8PSK PAM4 QAM16 QAM64 CPFSK GFSK DSB-AM SSB-AM WBFM \
CW Costas FH-CW LFM-Single LFM-Repeated Phase-Coded-Binary Polyphase-Coded Pulsed-CW noise"   # = nz_common.CLASSES
mkdir -p $EXP/logs $EXP/checkpoints

AWGN="--use_sota --sota_type=awgn --awgn_snr_min=0 --awgn_snr_max=30"
run() {  # run <tag> <channel dir> <noise args> [extra args...]
  $PY -u TPrime_transformer_train.py --wchannel=None --use-gpu --Layers=6 --Epochs=$EPOCHS --Learning_rate=0.0002 \
    --Batch_size=122 --Slice_length=64 --Sequence_length=16 --Positional_encoder=True $3 \
    --raw_path=$RAW --dataset_ratio=1.0 --channel_path=$2 --chan_aug_skip noise --silent_label noise \
    --patience=$PATIENCE --min_delta=$MIN_DELTA --loader_workers=$WORKERS \
    --protocols $CLASSES --postfix=$1 --cp_path=$EXP/checkpoints/$1 ${@:4} > $EXP/logs/$1.log 2>&1
}
CMAT="--use_channel_aug --chan_mapping physical"
for r in $RUNS; do
  case $r in
    nz_inh_noaug)    run $r $CH/InH/all --no_noise & ;;
    nz_inh_baseline) run $r $CH/InH/all "$AWGN" & ;;
    nz_inh_cmat)     run $r $CH/InH/all "$AWGN" $CMAT & ;;
    nz_ota_cmat)     run $r $CH/POWDER/all "$AWGN" $CMAT & ;;
    nz_p1023_cmat)   run $r $CH/POWDER_1023/all "$AWGN" $CMAT & ;;
    nz_p1107_cmat)   run $r $CH/POWDER_1107/all "$AWGN" $CMAT & ;;
  esac
done
wait
echo "TRAINING DONE $(date)"
