#!/bin/bash
# T-PRIME CMAT models for the POWDER OTA test sets, using the measured POWDER channels (/mnt/hdd/CMAT_channels/POWDER).
# The synthetic training windows are the InH experiment's (site-independent: the same library tastes at native
# rates), and the hyperparameters match the InH runs. The baselines need no retraining: eval_ota.py reuses
# inh_baseline, inh_noaug, inh_phase and inh_cmat from experiments/inh_cmat.
#   ota_cmat              all POWDER links' channels, AWGN 0-30 dB
#   ota_cmat_moran        channels of the Moran-transmitted links only, AWGN 0-30 dB
#   ota_cmat_ustar        channels of the USTAR-transmitted links only, AWGN 0-30 dB
#   ota_lowsnr_baseline   no channels, AWGN -10-30 dB (the POWDER windows are mostly below 0 dB)
#   ota_lowsnr_cmat       all POWDER links' channels, AWGN -10-30 dB
# Env overrides: EPOCHS, PATIENCE, MIN_DELTA, WORKERS, RUNS (subset of the names above).
EXP=/home/sat3737/Measure-Once-Train-Often/experiments/powder_ota_cmat
cd /home/sat3737/t-prime-ext/TPrime_transformer   # training code: t-prime-ext, branch hcro
PY=/home/sat3737/venvs/tprime/bin/python
RAW=$EXP/data/OTA_SYNTH            # links to experiments/inh_cmat/data/INH_SYNTH
CH=/mnt/hdd/CMAT_channels/POWDER   # = ota_common.CHANNELS (README inside)
EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-15}
MIN_DELTA=${MIN_DELTA:-0.01}
WORKERS=${WORKERS:-7}
RUNS=${RUNS:-"ota_cmat ota_cmat_moran ota_cmat_ustar ota_lowsnr_baseline ota_lowsnr_cmat"}
CLASSES="5G-NR-DL LTE-DL Bluetooth WiFi-802.11g WiFi-802.11n-HT-Mixed WiFi-802.11ax-HE-SU WiFi-802.11b LoRa NB-IoT \
Zigbee-802.15.4-OQPSK ATSC-8VSB FHFM-Generic OFDM-Generic BPSK QPSK 8PSK PAM4 QAM16 QAM64 CPFSK GFSK DSB-AM SSB-AM WBFM \
CW Costas FH-CW LFM-Single LFM-Repeated Phase-Coded-Binary Polyphase-Coded Pulsed-CW"   # = inh_common.CLASSES
mkdir -p $EXP/logs $EXP/checkpoints

run() {  # run <tag> <channel dir> <snr min> [extra args...]
  $PY -u TPrime_transformer_train.py --wchannel=None --use-gpu --Layers=6 --Epochs=$EPOCHS --Learning_rate=0.0002 \
    --Batch_size=122 --Slice_length=64 --Sequence_length=16 --Positional_encoder=True \
    --use_sota --sota_type=awgn --awgn_snr_min=$3 --awgn_snr_max=30 --raw_path=$RAW --dataset_ratio=1.0 --channel_path=$2 \
    --patience=$PATIENCE --min_delta=$MIN_DELTA --loader_workers=$WORKERS \
    --protocols $CLASSES --postfix=$1 --cp_path=$EXP/checkpoints/$1 ${@:4} > $EXP/logs/$1.log 2>&1
}
for r in $RUNS; do
  case $r in
    ota_cmat)            run $r $CH/all 0 --use_channel_aug --chan_mapping physical & ;;
    ota_cmat_moran)      run $r $CH/moran_tx 0 --use_channel_aug --chan_mapping physical & ;;
    ota_cmat_ustar)      run $r $CH/ustar_tx 0 --use_channel_aug --chan_mapping physical & ;;
    ota_lowsnr_baseline) run $r $CH/all -10 & ;;
    ota_lowsnr_cmat)     run $r $CH/all -10 --use_channel_aug --chan_mapping physical & ;;
  esac
done
wait
echo "TRAINING DONE $(date)"
