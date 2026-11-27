"""Shared paths, capture discovery and the OFDM sounding receiver for the POWDER CMAT experiment.

The POWDER (Shout) sessions loop one 38400-sample frame of the MATLAB OFDM example
(OFDMEndToEndExample, BWIndex 5: FFT 2048, CP 512, 1200 used subcarriers at 15 kHz, 30.72 MS/s).
Symbol 0 is the ZC sync symbol and symbol 1 the reference symbol used for channel estimation.
The transmitted frame is identical to /mnt/ssd/normalized_waveforms/OFDM_peaknorm.bin.
"""
import glob, json, os, re
import numpy as np
from scipy.signal import fftconvolve

EXP = os.path.dirname(os.path.abspath(__file__))
TPRIME = '/home/sat3737/t-prime-ext'
POWDER_ROOT = '/mnt/hdd/waveform_datasets/POWDER_sounding_2026-10-09'   # moved from /mnt/ssd/Pdata_10.9/data on 2026-10-21
TX_FRAME_FILE = '/mnt/ssd/normalized_waveforms/OFDM_peaknorm.bin'

FS = 30.72e6
NFFT, CP = 2048, 512
SYM = NFFT + CP              # 2560
FRAME = 15 * SYM             # 38400
REF_SYM = 1                  # 0-based index of the reference symbol
# used subcarriers in fftshift order: 600 below DC, DC null, 600 above (helperOFDMRx.m nullIdx)
USED = np.r_[NFFT // 2 - 600:NFFT // 2, NFFT // 2 + 1:NFFT // 2 + 601]
BACKOFF = 32                 # FFT window starts this many samples before the CP ends (phase compensated)
DETECT_CORR = 0.06           # normalised frame-correlation peak; noise-only captures give ~0.02


def tx_frame():
    return np.fromfile(TX_FRAME_FILE, dtype=np.complex64).astype(np.complex128)


def parse_session(name):
    """'peaknorm_MoranTX_2026-10-09_17-39-08' -> ('peaknorm', 'moran', '17-39-08')."""
    m = re.match(r'(peaknorm_)?(\w+?)TX_\d{4}-\d\d-\d\d_(\d\d-\d\d-\d\d)$', name)
    return ('peaknorm' if m.group(1) else 'normal'), m.group(2).lower(), m.group(3)


def list_captures(root=POWDER_ROOT):
    """One dict per IQ capture file: session, variant, tx, rx, rep, path."""
    caps = []
    for sd in sorted(glob.glob(os.path.join(root, '*TX_*'))):
        sess = os.path.basename(sd)
        variant, tx, t = parse_session(sess)
        for f in sorted(glob.glob(os.path.join(sd, 'iq_captures_cf32le', '*.bin'))):
            m = re.match(r'cnode-(\w+)-dd-b210_capture_(\d+)\.bin', os.path.basename(f))
            caps.append(dict(session=sess, variant=variant, tx=tx, rx=m.group(1), rep=int(m.group(2)),
                             link=f'{tx}->{m.group(1)}', path=f))
    return caps


def load_capture(path):
    return np.fromfile(path, dtype=np.complex64).astype(np.complex128)


def sync_capture(r, x=None):
    """CFO-correct a capture and locate the frames.

    Coarse CFO from the CP (lag-NFFT autocorrelation, +-7.5 kHz range), refined with the frame periodicity
    (lag-FRAME autocorrelation, +-400 Hz range). Frame timing from cross-correlation with the known TX frame;
    the correlation peak (strongest path) becomes delay 0 of the channel estimates.
    Returns dict(r=corrected capture, cfo_hz, corr=normalised correlation peak, starts=starts of the frames
    that lie fully inside the capture).
    """
    x = tx_frame() if x is None else x
    n = np.arange(len(r))
    a = np.vdot(r[:-NFFT], r[NFFT:])
    f1 = np.angle(a) * FS / (2 * np.pi * NFFT)
    r1 = r * np.exp(-2j * np.pi * f1 * n / FS)
    b = np.vdot(r1[:-FRAME], r1[FRAME:])
    f2 = np.angle(b) * FS / (2 * np.pi * FRAME)
    r2 = r1 * np.exp(-2j * np.pi * f2 * n / FS)

    c = np.abs(fftconvolve(r2, np.conj(x[::-1]), mode='valid'))
    e = np.concatenate([[0.0], np.cumsum(np.abs(r2) ** 2)])
    c = c / (np.linalg.norm(x) * np.sqrt(e[FRAME:FRAME + len(c)] - e[:len(c)]) + 1e-30)
    p0 = int(np.argmax(c))
    starts = list(range(p0 % FRAME, len(r2) - FRAME + 1, FRAME))
    return dict(r=r2, cfo_hz=float(f1 + f2), corr=float(c[p0]), starts=starts)


def frame_noise_var(r, starts):
    """Per-sample receiver noise power from frame-to-frame consistency.

    The TX loops one frame and the links are static, so after removing each symbol's common phase the
    difference between the frames and their mean is receiver noise (TX distortion repeats every frame and
    cancels). Works in-band, unlike guard-bin estimates, which TX spectral regrowth inflates."""
    F = np.stack([r[s:s + FRAME] for s in starts]).reshape(len(starts), FRAME // SYM, SYM)
    m = F.mean(0)
    for _ in range(2):
        F = F * np.exp(-1j * np.angle(np.einsum('fsn,sn->fs', F, np.conj(m))))[..., None]
        m = F.mean(0)
    return float(np.mean(np.abs(F - m) ** 2) * len(starts) / (len(starts) - 1))


_K = np.arange(NFFT) - NFFT // 2
KNOWN_SYMS = [REF_SYM] + list(range(3, FRAME // SYM))  # reference + data symbols (sync/header are sparse)


def symbol_spectrum(r, w):
    """fftshifted FFT of the window starting BACKOFF samples before the end of the CP at `w`, phase-corrected so
    that delay 0 stays at the frame timing."""
    return np.fft.fftshift(np.fft.fft(r[w - BACKOFF:w - BACKOFF + NFFT])) * np.exp(2j * np.pi * _K * BACKOFF / NFFT)


def tx_symbol_spectra(x=None):
    x = tx_frame() if x is None else x
    return {s: np.fft.fftshift(np.fft.fft(x[s * SYM + CP:s * SYM + CP + NFFT]))[USED] for s in range(FRAME // SYM)}


def ls_channel_ref(r, start, XS):
    """MATLAB-equivalent estimate (helperOFDMChannelEstimation's chanEstCurrent): reference symbol only,
    H_k = R_k / X_k on the 1200 used subcarriers, ascending frequency, DC excluded."""
    return symbol_spectrum(r, start + REF_SYM * SYM + CP)[USED] / XS[REF_SYM]


def ls_channel_frame(r, start, XS):
    """LS estimate from all 13 known symbols of one frame (reference + 12 data; the TX loops a known frame),
    each symbol's common phase aligned before averaging. ~11 dB less noise than the reference symbol alone and
    averages out the TX distortion, which differs from symbol to symbol."""
    Hs = np.stack([symbol_spectrum(r, start + s * SYM + CP)[USED] / XS[s] for s in KNOWN_SYMS])
    H = Hs.mean(0)
    for _ in range(2):
        Hs = Hs * np.exp(-1j * np.angle(Hs @ np.conj(H)))[:, None]
        H = Hs.mean(0)
    return H


def to_cir(H):
    F = np.zeros(NFFT, complex)
    F[USED] = H
    F[NFFT // 2] = (H[599] + H[600]) / 2
    return np.fft.ifft(np.fft.ifftshift(F))


def denoise_channel(H, pre=16, post=256, noise_taps=(512, NFFT - 256)):
    """Keep CIR taps in [-pre, post) and return (H_denoised, snr_raw_db, snr_denoised_db).

    The noise per tap is measured on taps far outside the delay spread (noise_taps), where the CIR is noise only;
    snr_raw is the per-subcarrier estimate SNR before windowing, snr_denoised after."""
    h = to_cir(H)
    n_tap = np.mean(np.abs(h[noise_taps[0]:noise_taps[1]]) ** 2)
    keep = np.zeros(NFFT, bool)
    keep[:post] = True
    keep[NFFT - pre:] = True
    sig = max(np.sum(np.abs(h[keep]) ** 2) - keep.sum() * n_tap, 1e-30)
    hd = np.where(keep, h, 0)
    Hd = np.fft.fftshift(np.fft.fft(hd))[USED]
    return Hd, float(10 * np.log10(sig / (NFFT * n_tap))), float(10 * np.log10(sig / (keep.sum() * n_tap)))


def load_json(p):
    with open(p) as f:
        return json.load(f)
