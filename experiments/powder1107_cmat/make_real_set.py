"""Real POWDER 2026-11-07 test sets: 1024-sample windows from powder_1107_cleaned at native sample rates, one set per
link (Moran -> USTAR roof X310, EBC -> Guesthouse, Guesthouse -> EBC), every TX gain of the sweep included.

Same procedure as experiments/powder1023_cmat/make_real_set.py. Each array is (copies, N), every row aligned with its
source; the copies are treated as one contiguous sequence and windows never wrap past its end. Windows are drawn only
where the aligned source holds signal (inh_common.active_starts), up to --n per array. The per-window SINR is a
least-squares fit of the aligned source through taps -4..4, against the residual (the dataset's fit_snr_fir9_db is the
same measure over the whole array).
Output: <out>/{x310,ebc_gh,gh_ebc}.npz with x (n, 1024) complex64, label, tx_gain, run, package, timing, taste, fname,
fs, start, sinr_db, classes.
"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from p1107_common import EXP, DATA, CLASSES, WIN, SETS, metadata, load_source, active_starts

HALF = 4


def sample_file(job):
    r, n, seed = job
    rng = np.random.default_rng(seed)
    flat = np.load(os.path.join(DATA, r['file']), mmap_mode='r').reshape(-1)
    s, fs = load_source(r['source_waveform'])
    N = len(s)
    ok = np.zeros(N, bool)
    ok[active_starts(s)] = True
    cand = np.flatnonzero(ok[np.arange(len(flat) - WIN + 1) % N])
    if len(cand) == 0:
        return None
    starts = np.sort(rng.choice(cand, min(n, len(cand)), replace=False))
    X, S = [], []
    for p in starts:
        w = np.asarray(flat[p:p + WIN]).astype(np.complex128)
        se = s[(p - HALF + np.arange(WIN + 2 * HALF)) % N]
        A = np.stack([se[2 * HALF - k:2 * HALF - k + WIN] for k in range(2 * HALF + 1)], 1)  # A[:, k] = s[n - (k - HALF)]
        h, *_ = np.linalg.lstsq(A, w, rcond=None)
        fit = A @ h
        S.append(10 * np.log10(np.sum(np.abs(fit) ** 2) / max(np.sum(np.abs(w - fit) ** 2), 1e-30)))
        X.append(w.astype(np.complex64))
    k = len(starts)
    rep = lambda v: [v] * k
    return dict(x=np.stack(X), label=np.full(k, CLASSES.index(r['class_name'])), tx_gain=np.full(k, int(r['tx_gain_db'])),
                run=rep(r['run']), package=rep(r['package']), timing=rep(r['timing_status']), taste=rep(r['taste_id']),
                fname=rep(r['file']), fs=np.full(k, fs), start=starts, sinr_db=np.array(S))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(EXP, 'data/REAL'))
    ap.add_argument('--n', type=int, default=8, help='windows per array')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = metadata()
    for link, tag in SETS.items():
        rows = d[d.link == link].to_dict('records')
        jobs = [(r, a.n, a.seed * 1000003 + i) for i, r in enumerate(rows)]
        with ProcessPoolExecutor(a.workers) as ex:
            parts = [p for p in ex.map(sample_file, jobs, chunksize=16) if p is not None]
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        out['classes'] = np.array(CLASSES)
        np.savez(os.path.join(a.out, f'{tag}.npz'), **out)
        s, g = out['sinr_db'], out['tx_gain']
        print(f'{link}: {len(s)} windows from {len(parts)} of {len(rows)} arrays; median SINR by TX gain: '
              + ', '.join(f'{v}: {np.median(s[g == v]):.1f}' for v in np.unique(g)), flush=True)
