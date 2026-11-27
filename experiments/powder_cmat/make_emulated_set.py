"""Channel-emulated POWDER test set for all six classes.

POWDER only has over-the-air OFDM, so the multi-class synthetic-to-POWDER gap is estimated by passing fresh
synthetic crops through the *held-out* measured channels (data/POWDER_CHANNELS/heldout, never used for training)
and adding AWGN on an SNR grid.
The channel is applied physically: linear convolution at 30.72 MS/s with the measured CIR (taps [-16, 256) of
the denoised estimate, with the response held at the measured edge values beyond +-9 MHz; see channel_fir).
CMAT's own apply_channel_via_fft is not used, because it maps the 15 kHz channel bins onto 30 kHz bins.
The same crops with AWGN only (no channel) are stored alongside, so the channel's effect can be read off at
equal SNR.
Output: <out>/emulated.npz with x_chan, x_awgn (n,1024) complex64, label, snr_db, chan_file, link.
"""
import argparse, csv, os, sys
import numpy as np
import scipy.io as sio
from powder_common import EXP, TPRIME, NFFT, USED

sys.path.insert(0, os.path.join(TPRIME, 'cmat_hcro'))
from make_synthetic_ds import CLASS_FILES, SRC_RATE_HZ, resample_cyclic  # noqa: E402

PROTOCOLS = ['5GNR', 'LoRa', 'Nbiot', 'OFDM', 'ssm', 'Zigbee']
WIN, PRE, POST = 1024, 16, 256


def channel_fir(H, edge=8):
    """Causal FIR (taps -PRE..POST-1 of the CIR, delayed by PRE) from a 1200-subcarrier estimate.

    The response beyond the measured +-9 MHz is unknown. It is extended by holding the mean of the outermost
    `edge` subcarriers, as the physical training mapping does. Zeroing it would strip the band edges of 5G NR
    (+-9.09 MHz), which the models use to tell 5G NR from OFDM (+-8.9 MHz): with a flat channel, baseline 5G NR
    recall drops from ~99% to 81%."""
    H = H.ravel()
    F = np.zeros(NFFT, complex)
    F[USED] = H
    F[NFFT // 2] = (H[599] + H[600]) / 2
    F[:USED[0]] = H[:edge].mean()
    F[USED[-1] + 1:] = H[-edge:].mean()
    h = np.fft.ifft(np.fft.ifftshift(F))
    return np.concatenate([h[NFFT - PRE:], h[:POST]])


def awgn(y, snr_db, rng):
    p = np.mean(np.abs(y) ** 2) / 10 ** (snr_db / 10)
    return y + np.sqrt(p / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/ssd/normalized_waveforms')
    ap.add_argument('--channels', default=os.path.join(EXP, 'data/POWDER_CHANNELS'))
    ap.add_argument('--out', default=os.path.join(EXP, 'data/POWDER_EMULATED'))
    ap.add_argument('--snrs', nargs='+', type=float, default=[-10, -5, 0, 5, 10, 15, 20, 25])
    ap.add_argument('--n', type=int, default=400, help='windows per class per SNR')
    ap.add_argument('--min_rel_power', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    idx = {r['file']: r for r in csv.DictReader(open(os.path.join(a.channels, 'index.csv')))}
    chan_files = sorted(f for f in os.listdir(os.path.join(a.channels, 'heldout')) if f.endswith('.mat'))
    firs = [channel_fir(sio.loadmat(os.path.join(a.channels, 'heldout', f))['chanEstCurrent']) for f in chan_files]
    L = PRE + POST
    XC, XA, Y, S, CF, LK = [], [], [], [], [], []
    for ci, cls in enumerate(PROTOCOLS):
        x = np.fromfile(os.path.join(a.src, CLASS_FILES[cls]), dtype=np.complex64).astype(np.complex128)
        if cls in SRC_RATE_HZ:
            x = resample_cyclic(x, SRC_RATE_HZ[cls])
        N = len(x)
        xx = np.concatenate([x, x[:WIN + L]])
        c = np.concatenate([[0.0], np.cumsum(np.abs(xx) ** 2)])
        p = (c[L - 1 + WIN:L - 1 + WIN + N] - c[L - 1:L - 1 + N]) / WIN   # power of the 1024 samples that are kept
        valid = np.flatnonzero(p >= a.min_rel_power * np.median(p))
        for snr in a.snrs:
            for s, k in zip(rng.choice(valid, a.n), rng.integers(0, len(firs), a.n)):
                seg = xx[s:s + WIN + L - 1]
                XC.append(awgn(np.convolve(seg, firs[k], mode='valid'), snr, rng))
                XA.append(awgn(seg[L - 1 - PRE:L - 1 - PRE + WIN], snr, rng))  # same samples, aligned, no channel
                Y.append(ci); S.append(snr); CF.append(chan_files[k]); LK.append(idx[chan_files[k]]['link'])
        print(f'{cls}: {len(a.snrs) * a.n} windows ({len(valid)}/{N} valid offsets)', flush=True)
    np.savez(os.path.join(a.out, 'emulated.npz'), x_chan=np.array(XC, np.complex64), x_awgn=np.array(XA, np.complex64),
             label=np.array(Y), snr_db=np.array(S), chan_file=np.array(CF), link=np.array(LK),
             classes=np.array(PROTOCOLS))
    print(f'{len(Y)} windows, {len(firs)} held-out channels from links {sorted(set(LK))}')
