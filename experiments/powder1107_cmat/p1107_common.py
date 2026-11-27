"""Paths and helpers for the POWDER 2026-11-07 TX-gain sweep.

Builds on experiments/inh_cmat (classes, source library, window rule, synthetic training set, reused models) and
experiments/powder1023_cmat (same three links, two weeks earlier).
Data: /mnt/hdd/wireless_waveforms/powder_1107_cleaned (README.txt, metadata/samples.csv), 3383 MHz, 30.72 MS/s raw:
  * the full package A (11 chunks, tastes up to 100 ms) at a sweep of TX gain settings per directed link:
      moran -> ustarroof (B210 -> rooftop X310)  40-75 dB in 5 dB steps
      ebc -> guesthouse (B210 -> B210)           55-75 dB (55 dB: 7 of 11 chunks)
      guesthouse -> ebc (B210 -> B210)           60-75 dB
  * arrays are (copies, N) at native rate, <class>/tx_gain_<g>dB/<file>.npy
  * sounding_ofdm/tx_gain_80dB/: 3 captures per link of 15 OFDM_x50_peak frames, CFO-corrected, frame-aligned
TX gain is a device setting, not calibrated radiated power.
Channels: /mnt/hdd/CMAT_channels/POWDER_1107, measured from those sounding captures (extract_channels.py).
"""
import os, sys
import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
INH_EXP = os.path.join(EXP, os.pardir, 'inh_cmat')
P1023_EXP = os.path.join(EXP, os.pardir, 'powder1023_cmat')
sys.path.insert(0, INH_EXP)
from inh_common import TPRIME, LIB, CLASSES, GROUP, WIN, TX_FRAME_FILE, load_source, active_starts  # noqa: E402,F401

DATA = '/mnt/hdd/wireless_waveforms/powder_1107_cleaned'
CHANNELS = '/mnt/hdd/CMAT_channels/POWDER_1107'
INH_SYNTH = os.path.join(INH_EXP, 'data/INH_SYNTH')          # site-independent synthetic training windows

# directed link as the dataset names it (tx_to_rx) -> short link name, test-set tag and display name
LINKS = {'moran_to_ustarroof': 'moran->ustar_roof', 'ebc_to_guesthouse': 'ebc->guesthouse',
         'guesthouse_to_ebc': 'guesthouse->ebc'}
SETS = {'moran->ustar_roof': 'x310', 'ebc->guesthouse': 'ebc_gh', 'guesthouse->ebc': 'gh_ebc'}
LINK_NAME = {'moran->ustar_roof': 'Moran → USTAR roof', 'ebc->guesthouse': 'EBC → Guesthouse',
             'guesthouse->ebc': 'Guesthouse → EBC'}


def metadata():
    """Waveform arrays with a short link name and the source taste's library path (from the TX package schedule)."""
    d = pd.read_csv(os.path.join(DATA, 'metadata/samples.csv'), low_memory=False)
    s = pd.read_csv(os.path.join(DATA, 'metadata/tx_package/schedule.csv'), low_memory=False)
    src = s.dropna(subset=['taste_id']).drop_duplicates('taste_id').set_index('taste_id').source_file
    d['source_waveform'] = d.taste_id.map(src)
    d['link'] = (d.tx_node + '_to_' + d.rx_node).map(LINKS)
    assert d.source_waveform.notna().all() and d.link.notna().all()
    return d
