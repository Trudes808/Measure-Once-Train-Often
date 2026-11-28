"""How much of each signal observation the transmitter is on.

A 1024-sample test window gives the classifier two observations: 16 slices of 64 samples with half-slice overlap,
544 samples each, starting at samples 0 and 480 of the window. The signal test sets accepted a window when it held half
of its taste's duty cycle (inh_common.active_starts), so in a low-duty radar taste one of the two observations can lie
entirely in a pulse gap. Such an observation holds receiver noise and carries a waveform label.

For every signal observation this script writes the share of its 544 samples at which the aligned source taste is
nonzero. Zero means the transmitter is silent for the whole observation.

Output: results/active_fraction.npz with <env>_<set>_active, one value per observation in test-set order (window 0
observation 0, window 0 observation 1, window 1 observation 0, ...), as eval_nz.py orders them.

The synthetic training windows were cut with the same rule, so the training set holds such observations too. The
script counts them per class in results/train_silent_observations.csv: with AWGN in training they are noise-only
examples that carry a waveform label.
"""
import glob
import os
import numpy as np
import pandas as pd
import scipy.io as sio
import nz_common as nc
from nz_common import EXP, WIN, CLASSES32, INH_SYNTH, load_source

SLICE, SEQ, OVERLAP_RATIO = 64, 16, 0.5                    # as eval_tprime.py and train.sh
STEP = SLICE - int(SLICE * OVERLAP_RATIO)
OBS = STEP * (SEQ - 1) + SLICE                             # samples per observation: 544
OFFSETS = list(range(0, WIN - OBS + 1, OBS))               # TPrimeDataset_Transformer.generate_windows
if OFFSETS[-1] + OBS < WIN:
    OFFSETS.append(WIN - OBS)                              # [0, 480]


def main():
    A = nc.arrays()
    source_of = {(e, s, f): w for e, s, f, w in zip(A.env, A.set, A.file, A.source_waveform)}
    cache, out = {}, {}
    for (env, st), path in nc.SETS.items():
        z = np.load(path, allow_pickle=True)
        fname, start = z['fname'], z['start']
        frac = np.empty((len(start), len(OFFSETS)), np.float32)
        order = np.argsort(fname, kind='stable')
        cut = np.flatnonzero(np.r_[True, fname[order][1:] != fname[order][:-1], True])
        for a, b in zip(cut[:-1], cut[1:]):
            idx = order[a:b]
            w = source_of[(env, st, fname[idx[0]])]
            if w not in cache:
                on = load_source(w)[0] != 0
                cache[w] = np.concatenate([[0], np.cumsum(np.resize(on, len(on) + WIN).astype(np.int64))]), len(on)
            c, N = cache[w]
            p = start[idx] % N                             # a window's position in the cyclic source
            for k, o in enumerate(OFFSETS):
                q = (p + o) % N
                frac[idx, k] = (c[q + OBS] - c[q]) / OBS
        out[f'{env}_{st}_active'] = frac.reshape(-1)
        print(f'{env}_{st}: {frac.size} observations, transmitter silent in {int((frac == 0).sum())} '
              f'({100 * np.mean(frac == 0):.2f}%)', flush=True)
    np.savez_compressed(os.path.join(EXP, 'results', 'active_fraction.npz'), **out)
    train_set()


def train_set():
    """Transmitter-silent observations among the clean synthetic training windows of each class."""
    rows = []
    for c in CLASSES32:
        files = sorted(glob.glob(os.path.join(INH_SYNTH, c, '*.mat')))
        silent = sum(int(not sio.loadmat(f)['waveform'][o:o + OBS, 0].any()) for f in files for o in OFFSETS)
        rows.append(dict(class_name=c, training_windows=len(files), training_observations=len(files) * len(OFFSETS),
                         silent_observations=silent, silent_share=silent / (len(files) * len(OFFSETS))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(EXP, 'results', 'train_silent_observations.csv'), index=False)
    print(f'training set: {int(df.silent_observations.sum())} of {int(df.training_observations.sum())} observations are '
          f'transmitter-silent', flush=True)


if __name__ == '__main__':
    main()
