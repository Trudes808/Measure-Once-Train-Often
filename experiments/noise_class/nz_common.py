"""Paths and helpers for the noise-class variant of the 32-class models (InH and POWDER).

The 32 waveform classes, the source library and the window rule come from experiments/inh_cmat. This experiment adds a
33rd class, 'noise', as the HCRO noise-class variant did (t-prime-ext/cmat_hcro/make_noise_class.py):
  * real noise is cut from the cleaned over-the-air arrays where the transmitter is silent. Every cleaned array is
    aligned sample-for-sample with its source taste, and the tastes keep their padding and pulse gaps as exact zeros,
    so a window whose aligned source is zero throughout (plus a guard on both sides) holds receiver noise and
    whatever interference was on the air, at that taste's native sample rate and through the same cleaning pipeline
    as the signal windows.
  * captures are split: NOISE_TRAIN captures feed the training noise class, all others the noise test windows.
"""
import os, sys
import numpy as np
import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(EXP, os.pardir)
for _p in ('powder1107_cmat', 'powder1023_cmat', 'powder_ota_cmat', 'inh_cmat'):
    sys.path.insert(0, os.path.join(ROOT, _p))
import inh_common as ic            # noqa: E402
import ota_common as oc            # noqa: E402
import p1023_common as c23         # noqa: E402
import p1107_common as c07         # noqa: E402
from inh_common import TPRIME, WIN, GROUP, load_source, active_starts   # noqa: E402,F401

NOISE = 'noise'
CLASSES32 = list(ic.CLASSES)
CLASSES = CLASSES32 + [NOISE]                       # model class order: the 32 waveforms, then noise
INH_SYNTH = os.path.join(ROOT, 'inh_cmat', 'data', 'INH_SYNTH')   # the 32 classes' synthetic training windows
SYNTH = os.path.join(EXP, 'data', 'SYNTH33')        # per-class links to INH_SYNTH plus noise/
REAL = os.path.join(EXP, 'data', 'REAL')            # test sets: the experiments' signal windows plus noise windows

# test sets in the order used everywhere: (environment, set tag) -> where its signal windows already are
SETS = {('inh', 'A'): os.path.join(ROOT, 'inh_cmat', 'data', 'INH_REAL', 'A.npz'),
        ('inh', 'B'): os.path.join(ROOT, 'inh_cmat', 'data', 'INH_REAL', 'B.npz'),
        ('p1016', 'moran'): os.path.join(ROOT, 'powder_ota_cmat', 'data', 'OTA_REAL', 'moran.npz'),
        ('p1016', 'ustar'): os.path.join(ROOT, 'powder_ota_cmat', 'data', 'OTA_REAL', 'ustar.npz'),
        **{('p1023', t): os.path.join(ROOT, 'powder1023_cmat', 'data', 'REAL', f'{t}.npz') for t in ('x310', 'ebc_gh', 'gh_ebc')},
        **{('p1107', t): os.path.join(ROOT, 'powder1107_cmat', 'data', 'REAL', f'{t}.npz') for t in ('x310', 'ebc_gh', 'gh_ebc')}}
# measured channel library of each environment's CMAT model
CHANNELS = {'inh': ic.CHANNELS, 'p1016': oc.CHANNELS, 'p1023': c23.CHANNELS, 'p1107': c07.CHANNELS}
GUARD_S = 10e-6     # guard on both sides of a noise window, in seconds (covers the measured delay spreads) ...
GUARD_MIN = 64      # ... and at least this many native-rate samples (resampler ringing, timing uncertainty)


def arrays():
    """One row per cleaned array of every 32-class test set.

    Columns: env, set, root (dataset folder), file, source_waveform, class_name, capture (one recording), tx_gain
    (2026-11-07 only, else -1)."""
    a = ic.snippets()
    inh = pd.DataFrame(dict(env='inh', set=a.package, root=ic.CLEANED, file=a.file, source_waveform=a.source_waveform,
                            class_name=a.class_name, capture='run' + a.run + '_' + a.package, tx_gain=-1))
    b = oc.metadata()
    p16 = pd.DataFrame(dict(env='p1016', set=b.tx, root=oc.OTA, file=b.file, source_waveform=b.source_waveform,
                            class_name=b.class_name, capture=b.run_id + '_' + b.rx, tx_gain=-1))
    c = c23.metadata()
    p23 = pd.DataFrame(dict(env='p1023', set=c.link.map(c23.SETS), root=c23.DATA, file=c.file,
                            source_waveform=c.source_waveform, class_name=c.class_name, capture=c.run_id, tx_gain=-1))
    e = c07.metadata()
    p07 = pd.DataFrame(dict(env='p1107', set=e.link.map(c07.SETS), root=c07.DATA, file=e.file,
                            source_waveform=e.source_waveform, class_name=e.class_name, capture=e.run,
                            tx_gain=e.tx_gain_db.astype(int)))
    return pd.concat([inh, p16, p23, p07], ignore_index=True)


def guard(fs):
    return max(GUARD_MIN, int(np.ceil(GUARD_S * fs)))


def silent_starts(s, g):
    """Offsets p into the cyclic source s for which s is exactly zero on [p - g, p + WIN + g)."""
    N, L = len(s), WIN + 2 * g
    z = np.resize(s == 0, N + L).astype(np.int64)        # cyclic extension (np.resize tiles)
    c = np.concatenate([[0], np.cumsum(z)])
    return (np.flatnonzero(c[L:L + N] - c[:N] == L) + g) % N


def silent_window_starts(n_flat, s, fs):
    """Start positions in a flattened (copies * N) array of the 1024-sample windows that are transmitter-silent.

    The guard must also lie inside the array, because the neighbouring samples belong to other tastes."""
    g = guard(fs)
    N = len(s)
    ok = np.zeros(N, bool)
    ok[silent_starts(s, g)] = True
    p = np.arange(g, n_flat - WIN - g + 1)
    return p[ok[p % N]] if len(p) else np.array([], int)
