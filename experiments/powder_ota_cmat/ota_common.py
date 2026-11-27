"""Paths and helpers for the POWDER OTA CMAT experiment (2026-10-16 Moran / USTAR transmissions).

This experiment builds on experiments/inh_cmat. The classes, source library, window rule and synthetic training
set are site-independent, so they are imported from there, and the InH models are reused as-is.
Data: /mnt/hdd/waveform_datasets/POWDER_cleaned (README.txt, metadata.csv). These are lean A packages (modulation,
protocol and radar subsets of package A, one copy per array, at native sample rates, with no sounding header),
sent at 3375 MHz from Moran (to guesthouse and ustar) and from USTAR (to moran and ebc).
Channels: /mnt/hdd/CMAT_channels/POWDER, measured on the same links from the 2026-10-09 sounding captures.
"""
import os, sys
import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
INH_EXP = os.path.join(EXP, os.pardir, 'inh_cmat')
sys.path.insert(0, INH_EXP)
from inh_common import TPRIME, LIB, CLASSES, GROUP, WIN, load_source, active_starts  # noqa: E402,F401

OTA = '/mnt/hdd/waveform_datasets/POWDER_cleaned'
CHANNELS = '/mnt/hdd/CMAT_channels/POWDER'
INH_SYNTH = os.path.join(INH_EXP, 'data/INH_SYNTH')          # site-independent synthetic training windows
NODE = {'cnode-moran-dd-b210': 'moran', 'cnode-ustar-dd-b210': 'ustar', 'cnode-ebc-dd-b210': 'ebc',
        'cnode-guesthouse-dd-b210': 'guesthouse'}
TXS = ['moran', 'ustar']   # the two test sets, compared the way packages A and B were for InH


def metadata():
    d = pd.read_csv(os.path.join(OTA, 'metadata.csv'), low_memory=False)
    d['tx'] = d.tx_node.map(NODE)
    d['rx'] = d.rx_node.map(NODE)
    d['link'] = d.tx + '->' + d.rx
    # USTAR slots are mostly placed by schedule inference; Moran rows predate those columns
    d['presence'] = d.transmission_presence.fillna('moran_pipeline')
    return d
