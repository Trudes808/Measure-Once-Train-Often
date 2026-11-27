"""Paths, classes, run metadata and window selection for the InH (indoor lab) CMAT experiment.

Data (see /mnt/hdd/waveform_datasets/InH_cleaned/README.txt):
  * InH_cleaned: OTA tastes cut per class, at each taste's native sample rate, shape (copies, N), every row
    aligned sample-for-sample with its source array; sounding_ofdm/ holds the header OFDM frames at 30.72 MS/s.
  * wireless_waveforms: the source library (release set = package A payloads, test_payload/ = package B payloads).
    Each .mat has 'iq' (N, 1) at the taste's native rate and 'meta'.
  * inlab_InH: the raw 122.88 MS/s N320 captures (not needed here).
All three live under /mnt/hdd/waveform_datasets (moved there from /mnt/ssd and /home/yl45488 on 2026-10-21).
The measured channel library is kept with the other CMAT libraries in /mnt/hdd/CMAT_channels/InH.
"""
import os, sys
import numpy as np
import pandas as pd
import scipy.io as sio

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(EXP, os.pardir, 'common'))
TPRIME = '/home/sat3737/t-prime-ext'
DATASETS = '/mnt/hdd/waveform_datasets'
CLEANED = os.path.join(DATASETS, 'InH_cleaned')
LIB = os.path.join(DATASETS, 'wireless_waveforms')
TX_FRAME_FILE = os.path.join(LIB, 'InH-ota/reference/OFDM_peak.bin')   # header frame, = OFDM_peaknorm.bin
CHANNELS = '/mnt/hdd/CMAT_channels/InH'                                # measured channel library (README inside)
FLAT_PHASE = os.path.join(EXP, 'data/INH_FLAT_PHASE')                   # random-phase ablation channels (synthetic)

# transmit order (InH-ota/build_schedule.py CLASS_ORDER); also the model's class index order
CLASSES = ['5G-NR-DL', 'LTE-DL', 'Bluetooth',
           'WiFi-802.11g', 'WiFi-802.11n-HT-Mixed', 'WiFi-802.11ax-HE-SU', 'WiFi-802.11b',
           'LoRa', 'NB-IoT', 'Zigbee-802.15.4-OQPSK', 'ATSC-8VSB', 'FHFM-Generic',
           'OFDM-Generic', 'BPSK', 'QPSK', '8PSK', 'PAM4', 'QAM16', 'QAM64',
           'CPFSK', 'GFSK', 'DSB-AM', 'SSB-AM', 'WBFM',
           'CW', 'Costas', 'FH-CW', 'LFM-Single', 'LFM-Repeated',
           'Phase-Coded-Binary', 'Polyphase-Coded', 'Pulsed-CW']
GROUP = {**{c: 'protocol' for c in CLASSES[:12]}, **{c: 'modulation' for c in CLASSES[12:21]},
         **{c: 'analog' for c in CLASSES[21:24]}, **{c: 'radar' for c in CLASSES[24:]}}

# run tag -> scenario (README.txt "Run scenarios")
SCENARIO = {'1': '85 in, LOS', '2': '85 in, NLOS', '3': '85 in, NLOS, board flat', '4': '85 in, LOS, strong reflector',
            '5': '153.5 in, LOS, strong reflector', '6': '153.5 in, pure LOS', '7': '153.5 in, NLOS, slanted reflector',
            '8': '153.5 in, NLOS, full blockage', '9': '360 in, LOS, back corner', '10': '360 in, NLOS, back corner',
            '10-1': 'NLOS, back corner near door', '12': 'NLOS, near door, RX behind whiteboard',
            '13': 'moving'}
# compact labels for plots (distance in m)
SCENARIO_SHORT = {'1': 'LOS 2.2 m', '2': 'NLOS 2.2 m', '3': 'NLOS 2.2 m, flat', '4': 'LOS 2.2 m, refl.',
                  '5': 'LOS 3.9 m, refl.', '6': 'LOS 3.9 m', '7': 'NLOS 3.9 m, slant', '8': 'NLOS 3.9 m, blocked',
                  '9': 'LOS 9.1 m', '10': 'NLOS 9.1 m', '10-1': 'NLOS, door', '12': 'NLOS, door, board',
                  '13': 'moving'}
RUNS = list(SCENARIO)
# two folds over runs for leave-runs-out CMAT; each mixes distances and LOS/NLOS
FOLDS = {'X': ['1', '3', '5', '7', '9', '10-1', '13'], 'Y': ['2', '4', '6', '8', '10', '12']}

WIN = 1024


def snippets():
    d = pd.read_csv(os.path.join(CLEANED, 'metadata/snippets.csv'))
    d['run'] = d['run'].astype(str)
    return d


def load_source(rel_path):
    """Source taste (complex128, 1-D) and its native sample rate."""
    m = sio.loadmat(os.path.join(LIB, rel_path))
    return m['iq'].ravel().astype(np.complex128), float(m['meta']['sample_rate_hz'][0, 0].squeeze())


def active_starts(s, min_frac=0.5):
    """Start offsets of WIN-sample windows of the cyclic source s that hold enough signal.

    A sample is active when |s| exceeds 1e-3 of the RMS over nonzero samples (padding and radar dead time are
    exactly zero in the source). A window qualifies when its active fraction is at least min_frac times the
    taste's own duty cycle: >= ~50% active for communications, and a pulse or two for low-duty radar.
    Returns offsets into s (windows wrap around, as the TX tiles copies back to back)."""
    a = np.abs(s)
    nz = a[a > 0]
    act = (a > 1e-3 * np.sqrt(np.mean(nz ** 2))).astype(float) if len(nz) else np.zeros(len(s))
    duty = act.mean()
    aa = np.concatenate([act, act[:WIN]])
    c = np.concatenate([[0.0], np.cumsum(aa)])
    frac = (c[WIN:WIN + len(s)] - c[:len(s)]) / WIN
    return np.flatnonzero(frac >= min_frac * duty) if duty > 0 else np.array([], int)


def cyclic_window(s, start, n=WIN, pre=0):
    """n samples of the cyclic sequence s from start - pre."""
    idx = (start - pre + np.arange(n + pre)) % len(s)
    return s[idx]
