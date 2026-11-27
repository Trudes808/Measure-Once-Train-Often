"""Real-world POWDER test set: 1024-sample windows of the over-the-air OFDM captures.

Only OFDM was transmitted at POWDER, so this set has one class. Captures that supplied CMAT training channels
(index.csv split == 'train') are excluded, as is every capture without a detectable signal.
Each window gets a wideband SNR, 10*log10(P_window / sigma^2 - 1), where sigma^2 is that capture's receiver
noise power from frame-to-frame consistency (powder_common.frame_noise_var). This is the same wideband SNR
definition the HCRO test set uses.
Tags per window: capture id, link, TX waveform variant ('normal' = OFDM_x50.bin, distorted at the TX;
'peaknorm' = OFDM_x50_peak.bin, the synthetic OFDM frame), and link_status relative to the training channels:
'seen' (same TX->RX link), 'reverse' (RX->TX of a training link) or 'unseen'.
Output: <out>/OFDM.npz with x (n,1024) complex64, fname, start, snr_db, link, variant, link_status.
"""
import argparse, csv, os
import numpy as np
from powder_common import EXP, DETECT_CORR, list_captures, load_capture, sync_capture, frame_noise_var, tx_frame

WIN = 1024

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--channels', default=os.path.join(EXP, 'data/POWDER_CHANNELS'))
    ap.add_argument('--out', default=os.path.join(EXP, 'data/POWDER_REAL'))
    ap.add_argument('--n_per_capture', type=int, default=400)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    idx = list(csv.DictReader(open(os.path.join(a.channels, 'index.csv'))))
    train_caps = {(r['session'], r['link'], int(r['rep'])) for r in idx if r['split'] == 'train'}
    train_links = {r['link'] for r in idx if r['split'] == 'train'}
    x = tx_frame()
    X, F, S, SNR, L, V, LS = [], [], [], [], [], [], []
    for c in list_captures():
        if (c['session'], c['link'], c['rep']) in train_caps:
            continue
        r = load_capture(c['path'])
        s = sync_capture(r, x)
        if s['corr'] < DETECT_CORR:
            continue
        nv = frame_noise_var(s['r'], s['starts'])
        st = np.sort(rng.integers(0, len(r) - WIN, a.n_per_capture))
        w = np.stack([r[i:i + WIN] for i in st]).astype(np.complex64)   # raw capture (no CFO correction)
        snr = 10 * np.log10(np.maximum(np.mean(np.abs(w) ** 2, axis=1) / nv - 1, 1e-3))
        rev = '->'.join(c['link'].split('->')[::-1])
        status = 'seen' if c['link'] in train_links else 'reverse' if rev in train_links else 'unseen'
        cid = f"{c['variant']}:{c['link']}:rep{c['rep']}"
        X.append(w); S.append(st); SNR.append(snr)
        F += [cid] * len(st); L += [c['link']] * len(st); V += [c['variant']] * len(st); LS += [status] * len(st)
        print(f'{cid:32s} {status:8s} floor {10*np.log10(nv):6.2f} dB  SNR pct10/50/90 = '
              f'{np.percentile(snr,10):6.1f} {np.percentile(snr,50):6.1f} {np.percentile(snr,90):6.1f}', flush=True)
    X = np.concatenate(X); SNR = np.concatenate(SNR)
    np.savez(os.path.join(a.out, 'OFDM.npz'), x=X, fname=np.array(F), start=np.concatenate(S), snr_db=SNR,
             link=np.array(L), variant=np.array(V), link_status=np.array(LS))
    print(f'OFDM: {len(X)} windows from {len(set(F))} captures; frac SNR>=0 dB {np.mean(SNR>=0):.2f}, '
          f'>=5 dB {np.mean(SNR>=5):.2f}')
