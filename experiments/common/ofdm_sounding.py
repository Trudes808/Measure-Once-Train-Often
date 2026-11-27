"""Channel estimation from the MathWorks OFDM sounding frame (OFDMEndToEndExample, BWIndex 5).

The frame is 38400 samples at 30.72 MS/s: FFT 2048, CP 512, 15 symbols, 1200 used subcarriers at 15 kHz.
Symbol 0 is the ZC sync symbol and symbol 1 the reference symbol. The TX loops one identical frame, so all 13
non-sparse symbols (reference + 12 data) are known pilots.

This is the receiver validated in experiments/powder_cmat (powder_common.py), shared here for later experiments.
Channel estimates use CMAT's format: 1200 used subcarriers, ascending frequency, DC excluded.
"""
import numpy as np

FS = 30.72e6
NFFT, CP = 2048, 512
SYM = NFFT + CP              # 2560
FRAME = 15 * SYM             # 38400
REF_SYM = 1
# used subcarriers in fftshift order: 600 below DC, DC null, 600 above (helperOFDMRx.m nullIdx)
USED = np.r_[NFFT // 2 - 600:NFFT // 2, NFFT // 2 + 1:NFFT // 2 + 601]
KNOWN_SYMS = [REF_SYM] + list(range(3, FRAME // SYM))  # reference + data symbols (sync/header are sparse)
BACKOFF = 32                 # FFT window starts this many samples before the CP ends (phase compensated)
_K = np.arange(NFFT) - NFFT // 2


def tx_symbol_spectra(x):
    """Used-subcarrier spectra of every symbol of the transmitted frame x (38400 samples)."""
    return {s: np.fft.fftshift(np.fft.fft(x[s * SYM + CP:s * SYM + CP + NFFT]))[USED] for s in range(FRAME // SYM)}


def symbol_spectrum(r, w):
    """fftshifted FFT of the window starting BACKOFF samples before the end of the CP at `w`, phase-corrected so
    that delay 0 stays at the frame timing."""
    return np.fft.fftshift(np.fft.fft(r[w - BACKOFF:w - BACKOFF + NFFT])) * np.exp(2j * np.pi * _K * BACKOFF / NFFT)


def ls_channel_frame(r, start, XS):
    """LS estimate from all 13 known symbols of the frame starting at `start`, each symbol's common phase aligned
    before averaging (~11 dB less noise than the reference symbol alone)."""
    Hs = np.stack([symbol_spectrum(r, start + s * SYM + CP)[USED] / XS[s] for s in KNOWN_SYMS])
    H = Hs.mean(0)
    for _ in range(2):
        Hs = Hs * np.exp(-1j * np.angle(Hs @ np.conj(H)))[:, None]
        H = Hs.mean(0)
    return H


def to_cir(H):
    """Channel impulse response at 30.72 MS/s (NFFT taps, delay 0 at index 0) from a 1200-subcarrier estimate."""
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
    Hd = np.fft.fftshift(np.fft.fft(np.where(keep, h, 0)))[USED]
    return Hd, float(10 * np.log10(sig / (NFFT * n_tap))), float(10 * np.log10(sig / (keep.sum() * n_tap)))


def frame_noise_var(frames):
    """Per-sample receiver noise power from frame-to-frame consistency of contiguous frames (n_frames, FRAME).

    The TX loops one frame and a static channel repeats it, so after removing each symbol's common phase the
    difference between the frames and their mean is receiver noise (TX distortion repeats every frame and cancels)."""
    F = np.asarray(frames).reshape(len(frames), FRAME // SYM, SYM)
    m = F.mean(0)
    for _ in range(2):
        F = F * np.exp(-1j * np.angle(np.einsum('fsn,sn->fs', F, np.conj(m))))[..., None]
        m = F.mean(0)
    return float(np.mean(np.abs(F - m) ** 2) * len(frames) / (len(frames) - 1))


def rms_delay_spread_ns(H, fs=FS, floor_db=25):
    """RMS delay spread of the CIR taps within floor_db of the strongest (includes the TX/RX filter response)."""
    p = np.abs(np.roll(to_cir(H), 64)[:464]) ** 2
    p = p * (p > p.max() * 10 ** (-floor_db / 10))
    t = np.arange(464) - 64
    mu = (p * t).sum() / p.sum()
    return float(np.sqrt((p * (t - mu) ** 2).sum() / p.sum()) / fs * 1e9)
