#!/bin/bash
# T-PRIME CMAT models for the POWDER 2026-10-23 test sets, using the channels measured from that campaign's sounding
# captures (/mnt/hdd/CMAT_channels/POWDER_1023). The synthetic training windows are the InH experiment's
# (site-independent) and the hyperparameters match the InH and 2026-10-16 POWDER runs. eval_1023.py reuses the
# earlier models (inh_*, ota_*) as they are.
#   p1023_cmat          all three links' channels (135 estimates)
#   p1023_cmat_x310     Moran -> USTAR roof channels only: the EBC <-> Guesthouse links are unseen links
#   p1023_cmat_b210     EBC <-> Guesthouse channels only: the Moran -> USTAR roof link is an unseen link
#   p1023_cmat_both     the 2026-10-09 POWDER library plus the 2026-10-23 one (data/CHANNELS_1009_1023)
#   p1023_cmat_rphase   the 2026-10-23 channels, each with 8 random common phases (data/CHANNELS_1023_RPHASE)
# All use AWGN 0-30 dB: the 2026-10-23 windows are mostly above 0 dB. Env overrides: EPOCHS, PATIENCE, MIN_DELTA,
# WORKERS, RUNS (subset of the names above).
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/powder1023_cmat
cd /home/sat3737/t-prime-ext/TPrime_transformer   # training code: t-prime-ext, branch hcro
PY=/home/sat3737/venvs/tprime/bin/python
RAW=$EXP/data/P1023_SYNTH               # per-class links to experiments/inh_cmat/data/INH_SYNTH
CH=/mnt/hdd/CMAT_channels/POWDER_1023   # = p1023_common.CHANNELS (README inside)
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-15}
MIN_DELTA=${MIN_DELTA:-0.01}
WORKERS=${WORKERS:-7}
RUNS=${RUNS:-"p1023_cmat p1023_cmat_x310 p1023_cmat_b210 p1023_cmat_both p1023_cmat_rphase"}
CLASSES="5G-NR-DL LTE-DL Bluetooth WiFi-802.11g WiFi-802.11n-HT-Mixed WiFi-802.11ax-HE-SU WiFi-802.11b LoRa NB-IoT \
Zigbee-802.15.4-OQPSK ATSC-8VSB FHFM-Generic OFDM-Generic BPSK QPSK 8PSK PAM4 QAM16 QAM64 CPFSK GFSK DSB-AM SSB-AM WBFM \
CW Costas FH-CW LFM-Single LFM-Repeated Phase-Coded-Binary Polyphase-Coded Pulsed-CW"   # = inh_common.CLASSES
mkdir -p $EXP/logs $EXP/checkpoints

run() {  # run <tag> <channel dir>
  $PY -u TPrime_transformer_train.py --wchannel=None --use-gpu --Layers=6 --Epochs=$EPOCHS --Learning_rate=0.0002 \
    --Batch_size=122 --Slice_length=64 --Sequence_length=16 --Positional_encoder=True \
    --use_sota --sota_type=awgn --awgn_snr_min=0 --awgn_snr_max=30 --raw_path=$RAW --dataset_ratio=1.0 \
    --channel_path=$2 --use_channel_aug --chan_mapping physical \
    --patience=$PATIENCE --min_delta=$MIN_DELTA --loader_workers=$WORKERS \
    --protocols $CLASSES --postfix=$1 --cp_path=$EXP/checkpoints/$1 > $EXP/logs/$1.log 2>&1
}
for r in $RUNS; do
  case $r in
    p1023_cmat)        run $r $CH/all & ;;
    p1023_cmat_x310)   run $r $CH/x310_link & ;;
    p1023_cmat_b210)   run $r $CH/b210_links & ;;
    p1023_cmat_both)   run $r $EXP/data/CHANNELS_1009_1023 & ;;
    p1023_cmat_rphase) run $r $EXP/data/CHANNELS_1023_RPHASE & ;;
  esac
done
wait
echo "TRAINING DONE $(date)"
