"""Shared paths, model names, plot style and loaders for the report_figures packet.

Nothing is retrained or re-evaluated here: every number comes from the experiments' saved predictions
(experiments/*/results and ~/t-prime-ext/results) through experiments/cross_env/cross_common.py, plus the extra
ablation models loaded below.

Model names used everywhere in the packet (the per-experiment notebooks use older names, see technical_specs.md):
  Baseline              synthetic only, no AWGN, no channel
  Baseline + AWGN       synthetic + AWGN
  Random phase + AWGN   synthetic + a flat channel with a random common phase + AWGN
  CMAT + AWGN           synthetic + the environment's own measured channels + AWGN
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SRC = os.path.dirname(os.path.abspath(__file__))
PACKET = os.path.dirname(SRC)
EXPERIMENTS = os.path.dirname(PACKET)
sys.path.insert(0, os.path.join(EXPERIMENTS, 'cross_env'))
from cross_common import SETS, ROLES, CLASSES32, HCRO_TO_32, TPR  # noqa: E402

FIG_DIR = os.path.join(PACKET, 'figures')
DATA_DIR = os.path.join(PACKET, 'figure_data')
TABLE_DIR = os.path.join(PACKET, 'tables')
CHANNEL_LIBS = '/mnt/hdd/CMAT_channels'

# --- names -----------------------------------------------------------------------------------------------------------
B, BA, RP, CM = 'Baseline', 'Baseline + AWGN', 'Random phase + AWGN', 'CMAT + AWGN'
SHORT = {'5G-NR-DL': '5G NR', 'LTE-DL': 'LTE', 'WiFi-802.11g': 'WiFi-11g', 'WiFi-802.11n-HT-Mixed': 'WiFi-11n',
         'WiFi-802.11ax-HE-SU': 'WiFi-11ax', 'WiFi-802.11b': 'WiFi-11b', 'Zigbee-802.15.4-OQPSK': 'Zigbee',
         'ATSC-8VSB': 'ATSC', 'FHFM-Generic': 'FHFM', 'OFDM-Generic': 'OFDM', 'LFM-Single': 'LFM single',
         'LFM-Repeated': 'LFM repeated', 'Phase-Coded-Binary': 'Phase-coded', 'Polyphase-Coded': 'Polyphase',
         'Pulsed-CW': 'Pulsed CW', 'Nbiot': 'NB-IoT', 'ssm': 'SSM', '5GNR': '5G NR', 'noise': 'Noise'}
short = lambda c: SHORT.get(c, c)
LINK_LABEL = {'x310': 'Moran → USTAR roof', 'ebc_gh': 'EBC → Guesthouse', 'gh_ebc': 'Guesthouse → EBC'}

# --- style: validated palette (dataviz skill, scripts/validate_palette.py, white surface) -------------------------------
# hue = model family: blue = no measured channels, orange = the environment's own measured channels,
# aqua = channels measured somewhere else. Line style and marker shape repeat the identity for greyscale print.
INK, INK2, MUTED, GRID, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ffffff'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4',
                                                           '#008300', '#6250d6', '#e34948')
LINK_COLOR = {'x310': VIOLET, 'ebc_gh': MAGENTA, 'gh_ebc': GREEN}
SEQ_BLUE = LinearSegmentedColormap.from_list('seq_blue', ['#f4f8fe', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
DOT, DASH = (0, (1, 1.6)), (0, (4, 1.8))
STYLE = {B: dict(color=BLUE, ls=DOT, marker='v', mfc=SURFACE),
         BA: dict(color=BLUE, ls='-', marker='o', mfc=BLUE),
         RP: dict(color=BLUE, ls=DASH, marker='s', mfc=SURFACE),
         CM: dict(color=ORANGE, ls='-', marker='o', mfc=ORANGE)}
W1, W2 = 3.5, 7.16   # single- and double-column widths, inches

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.6, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.titlecolor': INK, 'axes.titlesize': 8.5, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'axes.titlepad': 4, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'legend.frameon': False, 'lines.linewidth': 1.5, 'lines.markersize': 4.8, 'xtick.major.width': 0.5,
    'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'figure.dpi': 150,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
MANIFEST = []


def save(fig, group, name, data=None):
    """Write figures/<group>/<name>.pdf and .png, and the plotted numbers to figure_data/<name>.csv."""
    d = os.path.join(FIG_DIR, group); os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + '.pdf'), bbox_inches='tight', pad_inches=0.03)
    fig.savefig(os.path.join(d, name + '.png'), dpi=300, bbox_inches='tight', pad_inches=0.03)
    w, h = fig.get_size_inches()
    if data is not None:
        os.makedirs(DATA_DIR, exist_ok=True)
        data.to_csv(os.path.join(DATA_DIR, name + '.csv'), index=False)
    MANIFEST.append(dict(group=group, name=name, width_in=round(float(w), 2), height_in=round(float(h), 2),
                         data=name + '.csv' if data is not None else ''))
    plt.close(fig)
    print(f'  figure {group}/{name}  {w:.2f} x {h:.2f} in', flush=True)


def line(ax, x, y, name, style=None, **kw):
    st = dict(STYLE[name] if style is None else style)
    ax.plot(x, y, ls=st['ls'], marker=st['marker'], color=st['color'], mfc=st['mfc'], mec=st['color'], mew=1.1,
            label=kw.pop('label', name), clip_on=False, zorder=3, **kw)


# --- accuracy helpers -----------------------------------------------------------------------------------------------
EDGES = np.arange(-10, 25.1, 5.0)          # standard accuracy-vs-SNR range: -10 to 25 dB in 5 dB bins
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


def acc(y, p, m=None):
    if m is None:
        return float(np.mean(y == p)) if len(y) else np.nan
    return float(np.mean(y[m] == p[m])) if m.any() else np.nan


def acc_bins(y, p, s, edges=EDGES, min_n=200):
    """Accuracy and observation count per SNR bin; bins with fewer than min_n observations are NaN."""
    a, n = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s < hi)
        n.append(int(m.sum())); a.append(np.mean(y[m] == p[m]) if m.sum() >= min_n else np.nan)
    return np.array(a), np.array(n)


def recall_per_class(y, p, k, m=None, min_n=20):
    """Recall per true class (NaN when the class has fewer than min_n observations in the mask)."""
    if m is not None:
        y, p = y[m], p[m]
    out = np.full(k, np.nan)
    for i in range(k):
        mi = y == i
        if mi.sum() >= min_n:
            out[i] = np.mean(p[mi] == i)
    return out


def confusion(y, p, k):
    cm = np.zeros((k, k)); np.add.at(cm, (y, p), 1)
    return cm


# --- test sets --------------------------------------------------------------------------------------------------------
def load_sets():
    """Every test set of cross_common.SETS with labels, SNR and the three role models' predictions."""
    data = [dict(s, **s['load']()) for s in SETS]
    for d in data:
        d['label'] = f"{d['env']} {d['campaign']}: {d['name']}" if d['env'] != 'HCRO' else f"HCRO: {d['name']}"
    return data


_npz = lambda *p: np.load(os.path.join(*p))
_res = lambda exp: os.path.join(EXPERIMENTS, exp, 'results')


def load_hcro(variant='main'):
    """HCRO real test set with capture names; variant 'noise' swaps OFDM for a noise class."""
    runs = ({B: ('hcro_noaug', 'noaug'), BA: ('hcro_final', 'ssmfix_baseline'), CM: ('hcro_final', 'ssmfix_shiftfix_cmat')}
            if variant == 'main' else
            {B: ('hcro_noise', 'nz_noaug'), BA: ('hcro_noise', 'nz_baseline'), CM: ('hcro_noise', 'nz_cmat_long')})
    z = {r: _npz(TPR, d, f'preds_{k}.npz') for r, (d, k) in runs.items()}
    ref = z[BA]
    return dict(classes=[str(c) for c in ref['classes']], y=ref['y'], snr=ref['snr_db'].astype(float),
                fname=ref['fname'], pred={r: v['p'] for r, v in z.items()}, raw=z)


def load_inh(pkg):
    d = _res('inh_cmat'); meta = _npz(d, 'test_meta.npz')
    runs = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM: 'inh_cmat',
            CM + ', held-out runs': 'inh_cmat_oof', CM + ', original FFT mapping': 'inh_cmat_fft'}
    return dict(classes=CLASSES32, y=meta[f'{pkg}_y'], snr=meta[f'{pkg}_sinr'], run=meta[f'{pkg}_run'],
                fs=meta[f'{pkg}_fs'], taste=meta[f'{pkg}_taste'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{pkg}_p'] for r, k in runs.items()})


def load_p1016(tx):
    d = _res('powder_ota_cmat'); meta = _npz(d, 'test_meta.npz')
    runs = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM + ', InH channels': 'inh_cmat', CM: 'ota_cmat',
            CM + ', Moran-link channels': 'ota_cmat_moran', CM + ', USTAR-link channels': 'ota_cmat_ustar',
            BA + ', AWGN −10 to 30 dB': 'ota_lowsnr_baseline', CM + ', AWGN −10 to 30 dB': 'ota_lowsnr_cmat'}
    return dict(classes=CLASSES32, y=meta[f'{tx}_label'], snr=meta[f'{tx}_sinr_db'], link=meta[f'{tx}_link'],
                presence=meta[f'{tx}_presence'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{tx}_p'] for r, k in runs.items()})


def load_p1023(tag):
    d = _res('powder1023_cmat'); meta = _npz(d, 'test_meta.npz')
    runs = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM + ', InH channels': 'inh_cmat',
            CM + ', 10-09 channels': 'ota_cmat', CM: 'p1023_cmat', CM + ', X310-link channels': 'p1023_cmat_x310',
            CM + ', B210-link channels': 'p1023_cmat_b210', CM + ', 10-09 + 10-23 channels': 'p1023_cmat_both',
            CM + ', 10-23 channels with random phase': 'p1023_cmat_rphase'}
    return dict(classes=CLASSES32, y=meta[f'{tag}_label'], snr=meta[f'{tag}_sinr_db'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{tag}_p'] for r, k in runs.items()})


def load_p1107(tag):
    d = _res('powder1107_cmat'); meta = _npz(d, 'test_meta.npz')
    runs = {B: 'inh_noaug', BA: 'inh_baseline', RP: 'inh_phase', CM: 'p1107_cmat', CM + ', AWGN 5 to 30 dB': 'p1107_cmat_snr5',
            CM + ', 10-23 channels': 'p1023_cmat', CM + ', 10-09 channels, AWGN −10 to 30 dB': 'ota_lowsnr_cmat'}
    return dict(classes=CLASSES32, y=meta[f'{tag}_label'], snr=meta[f'{tag}_sinr_db'], gain=meta[f'{tag}_tx_gain'],
                pred={r: _npz(d, f'preds_{k}.npz')[f'real_{tag}_p'] for r, k in runs.items()})


def load_p1009():
    """POWDER 2026-10-09 emulated six-class set (AWGN-only and through held-out measured channels) and real OFDM."""
    d = _res('powder_cmat'); meta = _npz(d, 'test_meta.npz')
    files = {B: os.path.join(d, '_extra_noaug', 'preds_hcro_noaug.npz'), BA: os.path.join(d, 'preds_powder_baseline.npz'),
             CM: os.path.join(d, 'preds_powder_cmatphys.npz'),
             CM + ', original FFT mapping': os.path.join(d, 'preds_powder_cmat.npz'),
             CM + ', HCRO channels': os.path.join(d, 'preds_hcro_ssmfix_shiftfix_cmat.npz')}
    z = {r: np.load(f) for r, f in files.items()}
    classes = [str(c) for c in meta['classes']]
    return dict(classes=classes, em_y=meta['em_y'], em_snr=meta['em_snr'].astype(float), em_link=meta['em_link'],
                real_snr=meta['real_snr'].astype(float), real_link=meta['real_link'],
                real_y=np.full(len(meta['real_snr']), classes.index('OFDM')),
                em_chan={r: v['em_chan_p'] for r, v in z.items()},
                em_awgn={r: v['em_awgn_p'] for r, v in z.items() if 'em_awgn_p' in v.files},
                real={r: v['real_p'] for r, v in z.items()})


# --- noise-class variant of the 32-class models (experiments/noise_class) -----------------------------------------------
CLASSES33 = CLASSES32 + ['noise']
NZ = 32                                             # index of the noise class
NZ_SETS = {'inh': ['A', 'B'], 'p1016': ['moran', 'ustar'], 'p1023': list(LINK_LABEL), 'p1107': list(LINK_LABEL)}
NZ_CMAT = {'inh': 'nz_inh_cmat', 'p1016': 'nz_ota_cmat', 'p1023': 'nz_p1023_cmat', 'p1107': 'nz_p1107_cmat'}
NZ_NAME = {'inh': 'InH', 'p1016': 'POWDER 10-16', 'p1023': 'POWDER 10-23', 'p1107': 'POWDER 11-07'}
NZ_TAG = {'A': 'package A', 'B': 'package B', 'moran': 'Moran TX', 'ustar': 'USTAR TX', **LINK_LABEL}
_NZ_CACHE = {}
NZ_RESULTS = os.environ.get('NZ_RESULTS', _res('noise_class'))                       # NZ_RESULTS: another results folder
NZ_V1 = os.path.join(EXPERIMENTS, 'noise_class', 'v1_window_labels', 'results')      # the first runs, labelled per window


def _nz_file(name, folder=None):
    folder = folder or NZ_RESULTS
    if (folder, name) not in _NZ_CACHE:
        _NZ_CACHE[(folder, name)] = dict(_npz(folder, name))
    return _NZ_CACHE[(folder, name)]


def load_nz(env, tag):
    """A noise-class test set: the observations of the 32-class set's signal windows, in the same order, then those of
    the noise windows.

    Labels are per observation (noise_class/eval_nz.py). A window gives two observations, and one in which the aligned
    source is zero throughout (a pulse gap) is noise, in training and in the test sets:
      y           33-class index per observation (noise = 32)     y_window    the class of its window
      noise       y is noise                                      cut         it comes from a noise window
      silent      a transmitter-silent observation of a signal window (noise = cut | silent)
      snr         window SINR of the signal observations; NaN for every noise observation, so `snr >= t` selects signal
      snr_window  window SINR of every observation of a signal window, the silent ones included
      active      share of the observation in which the source is nonzero (NaN for the noise windows)
      host        for noise: the class of the taste the observation was cut from
    'pred' holds the 33-class role models, 'pred32' the 32-class role models on the same observations (their saved
    predictions on the signal windows, then what they call the noise windows) and 'pred_v1' the first 33-class runs,
    which were trained with every observation labelled by its window."""
    meta, key = _nz_file('test_meta.npz'), f'{env}_{tag}'
    runs = {B: 'nz_inh_noaug', BA: 'nz_inh_baseline', CM: NZ_CMAT[env]}
    n, cut, yw, sw = int(meta[f'{key}_n_signal']), meta[f'{key}_is_noise'], meta[f'{key}_label_window'], meta[f'{key}_sinr_db']
    active = np.concatenate([_nz_file('active_fraction.npz', _res('noise_class'))[f'{key}_active'].astype(float),
                             np.full(len(yw) - n, np.nan)])
    silent = active == 0
    y = meta[f'{key}_label']
    assert np.array_equal(silent, meta[f'{key}_silent']) and np.array_equal(y, np.where(silent, NZ, yw))
    d = dict(env=env, tag=tag, classes=CLASSES33, y=y, y_window=yw, snr=np.where(silent, np.nan, sw), snr_window=sw,
             noise=cut | silent, cut=cut, silent=silent, active=active, run=meta[f'{key}_run'], link=meta[f'{key}_link'],
             gain=meta[f'{key}_tx_gain'], capture=meta[f'{key}_capture'], fs=meta[f'{key}_fs'],
             host=np.where(silent, np.array(CLASSES33)[yw], meta[f'{key}_host_class']), n_signal=n,
             pred={r: _nz_file(f'preds_{k}.npz')[f'{key}_p'] for r, k in runs.items()},
             p_noise={r: _nz_file(f'preds_{k}.npz')[f'{key}_pn'].astype(float) for r, k in runs.items()},
             pred_all={k: _nz_file(f'preds_{k}.npz')[f'{key}_p'] for k in ['nz_inh_noaug', 'nz_inh_baseline'] + list(NZ_CMAT.values())},
             pred_v1={r: _nz_file(f'preds_{k}.npz', NZ_V1)[f'{key}_p'] for r, k in runs.items()})
    old = {'inh': load_inh, 'p1016': load_p1016, 'p1023': load_p1023, 'p1107': load_p1107}[env](tag)
    assert np.array_equal(old['y'], yw[:n]) and np.allclose(old['snr'], sw[:n]) and not cut[:n].any() and not silent[n:].any()
    assert all(len(v) == len(y) for v in d['pred_v1'].values())
    k32 = {B: 'inh_noaug', BA: 'inh_baseline', CM: NZ_CMAT[env][3:]}
    d['pred32'] = {r: np.concatenate([old['pred'][r], _nz_file(f'preds32_{k32[r]}.npz')[f'{key}_noise_p']]) for r in ROLES}
    return d


def load_nz_all():
    """Every noise-class test set, InH first, then POWDER by date."""
    return [load_nz(e, t) for e, tags in NZ_SETS.items() for t in tags]


# --- channel libraries ------------------------------------------------------------------------------------------------
LIBRARIES = [  # label, folder under CHANNEL_LIBS, environment
    ('HCRO, mobile OFDM capture', 'HCRO', 'HCRO'),
    ('InH, 13 lab runs', 'InH', 'InH'),
    ('POWDER 2026-10-09, five links', 'POWDER', 'POWDER'),
    ('POWDER 2026-10-23, three links', 'POWDER_1023', 'POWDER'),
    ('POWDER 2026-11-07, three links', 'POWDER_1107', 'POWDER'),
]


def library_index(folder):
    return pd.read_csv(os.path.join(CHANNEL_LIBS, folder, 'index.csv'))


def load_channels(folder, files):
    """|H| in dB, normalised to unit mean power, for the named files of a library's all/ folder: (n, 1200)."""
    import scipy.io as sio
    out = []
    for f in files:
        h = sio.loadmat(os.path.join(CHANNEL_LIBS, folder, 'all', f))['chanEstCurrent'].ravel()
        out.append(20 * np.log10(np.abs(h) / np.sqrt(np.mean(np.abs(h) ** 2)) + 1e-12))
    return np.array(out)


FREQ_MHZ = np.concatenate([np.arange(-600, 0), np.arange(1, 601)]) * 15e3 / 1e6   # the 1,200 sounded subcarriers
