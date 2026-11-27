"""Synthetic T-PRIME training set from the source library, at each taste's native sample rate.

Sources are the library tastes transmitted in package A (snippets.csv, package A rows): the release set with the
shared master payload. Package B (test_payload/, independent payloads) is never used for training.
Each taste is treated as cyclic, since the TX tiles its copies back to back. Window starts are drawn uniformly
from the offsets that hold enough signal (inh_common.active_starts), split evenly across a class's tastes.
Output: <out>/<class>/<i>.mat with 'waveform' (1024, 1) complex128 (T-PRIME's format), 'fs' (the window's
sample rate, used by --chan_mapping physical) and 'taste'.
"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.io as sio
from inh_common import EXP, CLASSES, WIN, snippets, load_source, active_starts, cyclic_window


def build_class(job):
    cls, sources, n, out, seed = job
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(out, cls), exist_ok=True)
    per = np.full(len(sources), n // len(sources))
    per[:n - per.sum()] += 1
    i = 0
    for (src, taste), k in zip(sources, per):
        s, fs = load_source(src)
        starts = active_starts(s)
        for st in rng.choice(starts, k, replace=len(starts) < k):
            sio.savemat(os.path.join(out, cls, f'{i:05d}.mat'),
                        {'waveform': cyclic_window(s, st).reshape(WIN, 1), 'fs': fs, 'taste': taste})
            i += 1
    return f'{cls}: {i} windows from {len(sources)} tastes'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(EXP, 'data/INH_SYNTH'))
    ap.add_argument('--n_per_class', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    d = snippets()
    d = d[d.package == 'A'].drop_duplicates('source_waveform')
    jobs = [(c, list(zip(g.source_waveform, g.taste_id)), a.n_per_class, a.out, a.seed + i)
            for i, (c, g) in enumerate((c, d[d.class_name == c].sort_values('taste_id')) for c in CLASSES)]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(build_class, jobs):
            print(msg, flush=True)
