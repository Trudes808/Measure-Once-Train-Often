"""Every real (and emulated) test set of the T-PRIME / CMAT experiments, with each set's three comparison models:

  Baseline          synthetic only, no AWGN in training
  Baseline + AWGN   synthetic + AWGN
  CMAT + AWGN       synthetic + the environment's own measured channels + AWGN

Nothing is re-evaluated here: predictions come from each experiment's results folder.
  HCRO      ~/t-prime-ext/results/hcro_final, hcro_noaug, hcro_noise (6-class models, X410 captures)
  POWDER    experiments/powder_cmat (2026-10-09 sounding; 6-class HCRO-family models, emulated + real OFDM),
            experiments/powder_ota_cmat (2026-10-16 lean A, Moran / USTAR TX),
            experiments/powder1023_cmat (2026-10-23, X310 link + B210 links)
  InH       experiments/inh_cmat (indoor lab, packages A and B)
The 32-class sets (InH, POWDER 10-16 and 10-23) share one SNR measure, the per-window SINR from a 9-tap least-squares
fit of the aligned source. HCRO uses a wideband SNR against the receiver noise floor, the 10-09 emulated set the
applied AWGN level, and the 10-09 real OFDM set a wideband SNR.
"""
import os
import numpy as np

EXP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(EXP, os.pardir)
TPR = '/home/sat3737/t-prime-ext/results'
ROLES = ['Baseline', 'Baseline + AWGN', 'CMAT + AWGN']
CLASSES32 = ['5G-NR-DL', 'LTE-DL', 'Bluetooth', 'WiFi-802.11g', 'WiFi-802.11n-HT-Mixed', 'WiFi-802.11ax-HE-SU',
             'WiFi-802.11b', 'LoRa', 'NB-IoT', 'Zigbee-802.15.4-OQPSK', 'ATSC-8VSB', 'FHFM-Generic', 'OFDM-Generic',
             'BPSK', 'QPSK', '8PSK', 'PAM4', 'QAM16', 'QAM64', 'CPFSK', 'GFSK', 'DSB-AM', 'SSB-AM', 'WBFM', 'CW',
             'Costas', 'FH-CW', 'LFM-Single', 'LFM-Repeated', 'Phase-Coded-Binary', 'Polyphase-Coded', 'Pulsed-CW']
# HCRO class name -> 32-class name, for the waveforms both families have
HCRO_TO_32 = {'5GNR': '5G-NR-DL', 'LoRa': 'LoRa', 'Nbiot': 'NB-IoT', 'Zigbee': 'Zigbee-802.15.4-OQPSK'}

_npz = lambda *p: np.load(os.path.join(*p))


def _hcro(variant):
    if variant == 'main':
        m = {'Baseline': _npz(TPR, 'hcro_noaug', 'preds_noaug.npz'),
             'Baseline + AWGN': _npz(TPR, 'hcro_final', 'preds_ssmfix_baseline.npz'),
             'CMAT + AWGN': _npz(TPR, 'hcro_final', 'preds_ssmfix_shiftfix_cmat.npz')}
    else:
        m = {r: _npz(TPR, 'hcro_noise', f'preds_{k}.npz') for r, k in
             zip(ROLES, ('nz_noaug', 'nz_baseline', 'nz_cmat_long'))}
    z = m['Baseline + AWGN']
    for v in m.values():
        assert np.array_equal(v['y'], z['y'])
    return dict(classes=[str(c) for c in z['classes']], y=z['y'], snr=z['snr_db'], pred={r: v['p'] for r, v in m.items()})


def _powder1009(kind):
    d = os.path.join(ROOT, 'powder_cmat', 'results')
    meta = _npz(d, 'test_meta.npz')
    files = {'Baseline': os.path.join(d, '_extra_noaug', 'preds_hcro_noaug.npz'),   # HCRO noaug: same synthetic set
             'Baseline + AWGN': os.path.join(d, 'preds_powder_baseline.npz'),
             'CMAT + AWGN': os.path.join(d, 'preds_powder_cmatphys.npz')}
    key = 'em_chan_p' if kind == 'emulated' else 'real_p'
    pred = {r: np.load(f)[key] for r, f in files.items()}
    classes = [str(c) for c in meta['classes']]
    if kind == 'emulated':
        y, snr = meta['em_y'], meta['em_snr'].astype(float)
    else:
        snr = meta['real_snr'].astype(float)
        y = np.full(len(snr), classes.index('OFDM'))
    return dict(classes=classes, y=y, snr=snr, pred=pred)


def _ota1016(tx):
    d = os.path.join(ROOT, 'powder_ota_cmat', 'results')
    meta = _npz(d, 'test_meta.npz')
    runs = {'Baseline': 'inh_noaug', 'Baseline + AWGN': 'inh_baseline', 'CMAT + AWGN': 'ota_cmat'}
    return dict(classes=CLASSES32, y=meta[f'{tx}_label'], snr=meta[f'{tx}_sinr_db'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{tx}_p'] for r, k in runs.items()})


def _p1023(tag):
    d = os.path.join(ROOT, 'powder1023_cmat', 'results')
    meta = _npz(d, 'test_meta.npz')
    runs = {'Baseline': 'inh_noaug', 'Baseline + AWGN': 'inh_baseline', 'CMAT + AWGN': 'p1023_cmat'}
    return dict(classes=CLASSES32, y=meta[f'{tag}_label'], snr=meta[f'{tag}_sinr_db'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{tag}_p'] for r, k in runs.items()})


def _p1107(tag):
    d = os.path.join(ROOT, 'powder1107_cmat', 'results')
    meta = _npz(d, 'test_meta.npz')
    runs = {'Baseline': 'inh_noaug', 'Baseline + AWGN': 'inh_baseline', 'CMAT + AWGN': 'p1107_cmat'}
    return dict(classes=CLASSES32, y=meta[f'{tag}_label'], snr=meta[f'{tag}_sinr_db'], gain=meta[f'{tag}_tx_gain'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{tag}_p'] for r, k in runs.items()})


def _inh(pkg):
    d = os.path.join(ROOT, 'inh_cmat', 'results')
    meta = _npz(d, 'test_meta.npz')
    runs = {'Baseline': 'inh_noaug', 'Baseline + AWGN': 'inh_baseline', 'CMAT + AWGN': 'inh_cmat'}
    return dict(classes=CLASSES32, y=meta[f'{pkg}_y'], snr=meta[f'{pkg}_sinr'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{pkg}_p'] for r, k in runs.items()})


# one row per test set; 'load' returns classes, y, snr and pred{role: argmax} per observation
SETS = [
    dict(env='HCRO', campaign='X410 captures', name='HCRO captures', package='Txpkg captures, 6 classes',
         rx='X410', snr_measure='wideband SNR vs noise floor', channels='HCRO 0937 OFDM capture (308)',
         family='hcro', in_confusion=True, load=lambda: _hcro('main')),
    dict(env='HCRO', campaign='X410 captures', name='HCRO captures, noise-class variant',
         package='OFDM swapped for a noise class', rx='X410', snr_measure='wideband SNR vs noise floor',
         channels='HCRO 0937 OFDM capture (308)', family='hcro_noise', in_confusion=False, load=lambda: _hcro('noise')),
    dict(env='POWDER', campaign='2026-10-09', name='Emulated: synthetic through held-out measured channels',
         package='HCRO synthetic, 6 classes', rx='B210', snr_measure='applied AWGN level',
         channels='POWDER 10-09 train split (36)', family='hcro', in_confusion=False, load=lambda: _powder1009('emulated')),
    dict(env='POWDER', campaign='2026-10-09', name='Real OFDM sounding only', package='OFDM sounding frame, 1 class',
         rx='B210', snr_measure='wideband SNR', channels='POWDER 10-09 train split (36)', family='hcro',
         in_confusion=False, load=lambda: _powder1009('real')),
    dict(env='POWDER', campaign='2026-10-16', name='Moran TX (-> guesthouse, ustar)', package='lean A, training payloads',
         rx='B210', snr_measure='9-tap SINR fit', channels='POWDER 10-09 (126)', family='32', in_confusion=True,
         load=lambda: _ota1016('moran')),
    dict(env='POWDER', campaign='2026-10-16', name='USTAR TX (-> moran, ebc)', package='lean A, training payloads',
         rx='B210', snr_measure='9-tap SINR fit', channels='POWDER 10-09 (126)', family='32', in_confusion=True,
         load=lambda: _ota1016('ustar')),
    dict(env='POWDER', campaign='2026-10-23', name='Moran -> USTAR roof', package='package A, training payloads',
         rx='X310', snr_measure='9-tap SINR fit', channels='POWDER 10-23 (135)', family='32', in_confusion=True,
         load=lambda: _p1023('x310')),
    dict(env='POWDER', campaign='2026-10-23', name='EBC -> Guesthouse', package='lean A, training payloads',
         rx='B210', snr_measure='9-tap SINR fit', channels='POWDER 10-23 (135)', family='32', in_confusion=True,
         load=lambda: _p1023('ebc_gh')),
    dict(env='POWDER', campaign='2026-10-23', name='Guesthouse -> EBC', package='lean A, training payloads',
         rx='B210', snr_measure='9-tap SINR fit', channels='POWDER 10-23 (135)', family='32', in_confusion=True,
         load=lambda: _p1023('gh_ebc')),
    # TX-gain sweep: in the summary tables and the POWDER confusion matrix; family '32_sweep' keeps it out of the
    # per-waveform averages. Notebook section 4 plots it by gain
    dict(env='POWDER', campaign='2026-11-07', name='Moran -> USTAR roof, TX gain 40-75 dB',
         package='package A, training payloads', rx='X310', snr_measure='9-tap SINR fit', channels='POWDER 11-07 (135)',
         family='32_sweep', in_confusion=True, load=lambda: _p1107('x310')),
    dict(env='POWDER', campaign='2026-11-07', name='EBC -> Guesthouse, TX gain 55-75 dB',
         package='package A, training payloads', rx='B210', snr_measure='9-tap SINR fit', channels='POWDER 11-07 (135)',
         family='32_sweep', in_confusion=True, load=lambda: _p1107('ebc_gh')),
    dict(env='POWDER', campaign='2026-11-07', name='Guesthouse -> EBC, TX gain 60-75 dB',
         package='package A, training payloads', rx='B210', snr_measure='9-tap SINR fit', channels='POWDER 11-07 (135)',
         family='32_sweep', in_confusion=True, load=lambda: _p1107('gh_ebc')),
    dict(env='InH', campaign='2026-10-09', name='Package A (13 runs)', package='package A, training payloads',
         rx='N320', snr_measure='9-tap SINR fit', channels='InH, 13 runs (3,453)', family='32', in_confusion=True,
         load=lambda: _inh('A')),
    dict(env='InH', campaign='2026-10-09', name='Package B (13 runs)', package='package B, independent payloads',
         rx='N320', snr_measure='9-tap SINR fit', channels='InH, 13 runs (3,453)', family='32', in_confusion=True,
         load=lambda: _inh('B')),
]
