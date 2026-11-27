"""Real (over-the-air) InH test sets: 1024-sample windows from the cleaned tastes, at their native sample rates.

Each cleaned file is (copies, N), its rows aligned sample-for-sample with the source array. The copies are read as
one contiguous sequence, and windows never wrap past its end. A window qualifies when the aligned source window
holds enough signal (inh_common.active_starts, the same rule as the synthetic set), so padding and radar dead
time are not tested as signal. Windows are drawn uniformly from the qualifying offsets, --n_A per package-A file
and --n_B per package-B file.

Per-window SINR: the window is least-squares fitted with a short FIR (taps -4..4 at the native rate) applied
to the aligned source, and SINR = |fit|^2 / |residual|^2. This counts noise, interference, distortion and
timing error, and absorbs the channel gain, phase and small delays.
Output: <out>/{A,B}.npz with x (n, 1024) complex64, label, run, taste, fname, fs, start, sinr_db, classes.
"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from inh_common import EXP, CLEANED, CLASSES, WIN, snippets, load_source, active_starts

HALF = 4  # FIR half-length for the SINR fit


def sample_file(job):
    r, n, seed = job
    rng = np.random.default_rng(seed)
    y = np.load(os.path.join(CLEANED, r['file']), mmap_mode='r')
    L = y.shape[0] * y.shape[1]
    s, fs = load_source(r['source_waveform'])
    N = len(s)
    ok = np.zeros(N, bool)
    ok[active_starts(s)] = True
    cand = np.flatnonzero(ok[np.arange(L - WIN + 1) % N])
    if len(cand) == 0:
        return None
    starts = np.sort(rng.choice(cand, min(n, len(cand)), replace=False))
    flat = y.reshape(-1)
    X, S = [], []
    for p in starts:
        w = np.asarray(flat[p:p + WIN]).astype(np.complex128)
        idx = (p - HALF + np.arange(WIN + 2 * HALF)) % N
        se = s[idx]
        A = np.stack([se[2 * HALF - k:2 * HALF - k + WIN] for k in range(2 * HALF + 1)], 1)  # A[:, k] = s[n - (k - HALF)]
        h, *_ = np.linalg.lstsq(A, w, rcond=None)
        fit = A @ h
        S.append(10 * np.log10(np.sum(np.abs(fit) ** 2) / max(np.sum(np.abs(w - fit) ** 2), 1e-30)))
        X.append(w.astype(np.complex64))
    k = len(starts)
    return dict(x=np.stack(X), label=np.full(k, CLASSES.index(r['class_name'])), run=[r['run']] * k,
                taste=[r['taste_id']] * k, fname=[r['file']] * k, fs=np.full(k, fs), start=starts, sinr_db=np.array(S))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(EXP, 'data/INH_REAL'))
    ap.add_argument('--n_A', type=int, default=6, help='windows per package-A file')
    ap.add_argument('--n_B', type=int, default=24, help='windows per package-B file (fewer, longer files)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = snippets()
    for pkg, n in (('A', a.n_A), ('B', a.n_B)):
        rows = d[d.package == pkg].to_dict('records')
        jobs = [(r, n, a.seed * 1000003 + i) for i, r in enumerate(rows)]
        with ProcessPoolExecutor(a.workers) as ex:
            parts = [p for p in ex.map(sample_file, jobs, chunksize=16) if p is not None]
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        out['classes'] = np.array(CLASSES)
        np.savez(os.path.join(a.out, f'{pkg}.npz'), **out)
        s = out['sinr_db']
        print(f'{pkg}: {len(s)} windows from {len(parts)} files; SINR pct10/50/90 = {np.percentile(s, 10):.1f} '
              f'{np.percentile(s, 50):.1f} {np.percentile(s, 90):.1f} dB', flush=True)
