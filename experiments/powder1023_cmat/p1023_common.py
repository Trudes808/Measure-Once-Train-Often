"""Paths and helpers for the POWDER 2026-10-23 CMAT experiment.

This experiment builds on experiments/inh_cmat and experiments/powder_ota_cmat. The classes, source library, window
rule and synthetic training set are site-independent, so they come from inh_common, and the earlier models are reused.
Data: /mnt/hdd/wireless_waveforms/POWDER_cleaned_1023 (README.txt, metadata.csv), captured 2026-10-23 at 3383 MHz:
  * Moran B210 -> USTAR rooftop X310: the full package A (11 chunks); arrays are (copies, N) at native rate
  * EBC B210 -> Guesthouse B210 and the reverse: lean A (modulation, protocol and radar subsets), one copy per array
  * sounding_ofdm/: 3 captures per link of 15 header frames (OFDM_x50_peak), CFO-corrected and frame-aligned
Channels: /mnt/hdd/CMAT_channels/POWDER_1023, measured from those sounding captures (extract_channels.py).
"""
import os, sys
import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
INH_EXP = os.path.join(EXP, os.pardir, 'inh_cmat')
OTA_EXP = os.path.join(EXP, os.pardir, 'powder_ota_cmat')
sys.path.insert(0, INH_EXP)
from inh_common import TPRIME, LIB, CLASSES, GROUP, WIN, TX_FRAME_FILE, load_source, active_starts  # noqa: E402,F401

DATA = '/mnt/hdd/wireless_waveforms/POWDER_cleaned_1023'
CHANNELS = '/mnt/hdd/CMAT_channels/POWDER_1023'
CHANNELS_1009 = '/mnt/hdd/CMAT_channels/POWDER'                # 2026-10-09 sounding, other links
INH_SYNTH = os.path.join(INH_EXP, 'data/INH_SYNTH')          # site-independent synthetic training windows
OTA_1016 = os.path.join(OTA_EXP, 'data/OTA_REAL')            # 2026-10-16 test windows, for the SINR comparison

# dataset connection -> short link name; also the test-set names, X310 link first
LINKS = {'Moran_B210_to_USTAR_rooftop_X310': 'moran->ustar_roof',
         'ebc_B210_to_guesthouse_B210': 'ebc->guesthouse',
         'guesthouse_B210_to_ebc_B210': 'guesthouse->ebc'}
SETS = {'moran->ustar_roof': 'x310', 'ebc->guesthouse': 'ebc_gh', 'guesthouse->ebc': 'gh_ebc'}   # link -> file tag
LINK_NAME = {'moran->ustar_roof': 'Moran → USTAR roof', 'ebc->guesthouse': 'EBC → Guesthouse',
             'guesthouse->ebc': 'Guesthouse → EBC'}
# sounding file tag -> link
SOUNDING_LINK = {'moranTX_ustarroofRX': 'moran->ustar_roof', 'ebcTX_guesthouseRX': 'ebc->guesthouse',
                 'guesthouseTX_ebcRX': 'guesthouse->ebc'}


def metadata():
    """Waveform arrays (the sounding rows dropped), with a short link name."""
    d = pd.read_csv(os.path.join(DATA, 'metadata.csv'), low_memory=False)
    d = d[d.class_name != 'sounding_ofdm'].copy()
    d['link'] = d.connection.map(LINKS)
    return d
