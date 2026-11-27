#!/bin/bash
# T-PRIME CMAT models for the POWDER 2026-11-07 TX-gain sweep, using the channels measured from that campaign's sounding
# captures (/mnt/hdd/CMAT_channels/POWDER_1107). The synthetic training windows are the InH experiment's
# (site-independent) and the recipe matches the InH and POWDER 10-23 CMAT runs. eval_1107.py reuses the earlier models
# (inh_noaug, inh_baseline, inh_phase, p1023_cmat) as they are.
#   p1107_cmat        all three links' 2026-11-07 channels (135 estimates), AWGN 0-30 dB, physical mapping
#   p1107_cmat_snr5   the same channels, AWGN 5-30 dB (the HCRO range: no training windows below 5 dB)
# Env overrides: EPOCHS, PATIENCE, MIN_DELTA, WORKERS, RUNS.
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/powder1107_cmat
cd /home/sat3737/t-prime-ext/TPrime_transformer   # training code: t-prime-ext, branch hcro
PY=/home/sat3737/venvs/tprime/bin/python
RAW=$EXP/data/P1107_SYNTH               # per-class links to experiments/inh_cmat/data/INH_SYNTH
CH=/mnt/hdd/CMAT_channels/POWDER_1107   # = p1107_common.CHANNELS (README inside)
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-15}
MIN_DELTA=${MIN_DELTA:-0.01}
WORKERS=${WORKERS:-7}
RUNS=${RUNS:-"p1107_cmat p1107_cmat_snr5"}
CLASSES="5G-NR-DL LTE-DL Bluetooth WiFi-802.11g WiFi-802.11n-HT-Mixed WiFi-802.11ax-HE-SU WiFi-802.11b LoRa NB-IoT \
Zigbee-802.15.4-OQPSK ATSC-8VSB FHFM-Generic OFDM-Generic BPSK QPSK 8PSK PAM4 QAM16 QAM64 CPFSK GFSK DSB-AM SSB-AM WBFM \
CW Costas FH-CW LFM-Single LFM-Repeated Phase-Coded-Binary Polyphase-Coded Pulsed-CW"   # = inh_common.CLASSES
mkdir -p $EXP/logs $EXP/checkpoints

run() {  # run <tag> <channel dir> <AWGN min dB>
  $PY -u TPrime_transformer_train.py --wchannel=None --use-gpu --Layers=6 --Epochs=$EPOCHS --Learning_rate=0.0002 \
    --Batch_size=122 --Slice_length=64 --Sequence_length=16 --Positional_encoder=True \
    --use_sota --sota_type=awgn --awgn_snr_min=$3 --awgn_snr_max=30 --raw_path=$RAW --dataset_ratio=1.0 \
    --channel_path=$2 --use_channel_aug --chan_mapping physical \
    --patience=$PATIENCE --min_delta=$MIN_DELTA --loader_workers=$WORKERS \
    --protocols $CLASSES --postfix=$1 --cp_path=$EXP/checkpoints/$1 > $EXP/logs/$1.log 2>&1
}
for r in $RUNS; do
  case $r in
    p1107_cmat)      run $r $CH/all 0 & ;;
    p1107_cmat_snr5) run $r $CH/all 5 & ;;
  esac
done
wait
echo "TRAINING DONE $(date)"
