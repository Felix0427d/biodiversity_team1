import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# W3A.py is in lab2: add the project root (the folder containing lab1, lab2, ...)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab2.W3A import read_mono, wav_path

# ----------------------------------------------------------------------------
# Chosen parameters (section 3)
# ----------------------------------------------------------------------------
NOTE_SEGMENT = (7.0, 7.3)    # long, stable note -> pitch
SEQ_B = (4.4, 6.6)           # short notes -> rhythm
SEQ_C = (6.9, 10.4)          # long notes -> rhythm
F_MIN = 500.0                # minimum f0 searched (Hz)
UPSAMPLE = 8                 # lag resolution factor
MIN_PEAK = 0.3               # minimum height of an accepted peak
ENV_MS = 10                  # envelope smoothing (ms)
RHYTHM_RANGE = (0.2, 1.5)    # lag range for the rhythm (s)
REMOVE_MEAN = True
UNBIASED = False

# Folder where the figures are saved (created next to this script)
FIG_DIR = Path(__file__).resolve().parent / "W4B_Figures"
FIG_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# 1. AUTOCORRELATION TOOL
# ----------------------------------------------------------------------------
def autocorrelation(x, remove_mean=REMOVE_MEAN, upsample=1, unbiased=UNBIASED):
    x = np.asarray(x, dtype=np.float64)
    if remove_mean:
        x = x - np.mean(x)
    n = len(x)
    n_fft = 1 << (2 * n - 1).bit_length()
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    r = np.fft.irfft(power, n=n_fft * upsample)[:n * upsample]
    r = r / r[0] if r[0] > 0 else r
    if unbiased:
        k = np.arange(len(r)) / upsample
        r = r * n / (n - k)
    return r


def first_peak(r, start, stop, min_height=MIN_PEAK):
    for i in range(max(start, 1), min(stop, len(r) - 1)):
        if r[i] > min_height and r[i] > r[i - 1] and r[i] >= r[i + 1]:
            return i
    return None


def parabolic_interpolation(r, i):
    denom = r[i - 1] - 2 * r[i] + r[i + 1]
    return i if denom == 0 else i + 0.5 * (r[i - 1] - r[i + 1]) / denom


def estimate_f0(segment, fs):
    """Returns (f0, period, autocorrelation) of a segment."""
    fs_eff = fs * UPSAMPLE
    r = autocorrelation(segment, upsample=UPSAMPLE)
    below = np.where(r < 0)[0]
    if len(below) == 0:
        return None, None, r
    i = first_peak(r, below[0], int(fs_eff / F_MIN))
    if i is None:
        return None, None, r
    lag = parabolic_interpolation(r, i)
    return fs_eff / lag, lag / fs_eff, r


def envelope(x, fs, ms=ENV_MS):
    k = max(1, int(fs * ms / 1000))
    return np.convolve(np.abs(x), np.ones(k) / k, mode="same")


def estimate_rhythm(segment, fs, env_ms=ENV_MS, remove_mean=REMOVE_MEAN, unbiased=UNBIASED):
    """Returns (note period in s, autocorrelation of the envelope)."""
    r = autocorrelation(envelope(segment, fs, env_ms), remove_mean=remove_mean, unbiased=unbiased)
    i = first_peak(r, int(RHYTHM_RANGE[0] * fs), int(RHYTHM_RANGE[1] * fs))
    if i is None:
        return None, r
    return parabolic_interpolation(r, i) / fs, r


def cut(x, fs, segment):
    return x[int(segment[0] * fs):int(segment[1] * fs)]


def fft_peak(segment, fs):
    w = np.hanning(len(segment))
    spectrum = np.abs(np.fft.rfft((segment - segment.mean()) * w))
    freqs = np.fft.rfftfreq(len(segment), 1 / fs)
    m = freqs >= F_MIN
    return freqs[m][np.argmax(spectrum[m])]


def peak_height(r, lag, fs_eff):
    return r[int(round(lag * fs_eff))]


def failure_rate(seg, fs, f_ref, snr_db, n_trials, rng):
    """% of f0 estimates that fail (no pitch or error > 2 %) at a given SNR."""
    p = np.mean((seg - seg.mean()) ** 2)
    sigma = np.sqrt(p / 10 ** (snr_db / 10))
    fails = 0
    for _ in range(n_trials):
        f0, _, _ = estimate_f0(seg + rng.normal(0, sigma, len(seg)), fs)
        if f0 is None or abs(f0 - f_ref) > 0.02 * f_ref:
            fails += 1
    return 100 * fails / n_trials


# ----------------------------------------------------------------------------
# 2. PARAMETER STUDY
# ----------------------------------------------------------------------------
def study_pitch(x, fs, n_trials=30, seed=0):
    rng = np.random.default_rng(seed)
    c = np.mean(NOTE_SEGMENT)
    fs_eff = fs * UPSAMPLE
    lengths = (0.005, 0.02, 0.3)
    f_ref, _, _ = estimate_f0(cut(x, fs, NOTE_SEGMENT), fs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    # (a) Segment length
    n_lag = int(fs_eff * 3 / 1000)
    lags_ms = 1000 * np.arange(n_lag) / fs_eff
    print("[Pitch] segment length")
    for L in lengths:
        seg = cut(x, fs, (c - L / 2, c + L / 2))
        f0, lag, r = estimate_f0(seg, fs)
        ax1.plot(lags_ms, r[:n_lag], label=f"{1000 * L:.0f} ms (f0 = {f0:.0f} Hz)")
        print(f"  {1000 * L:4.0f} ms : f0 = {f0:.0f} Hz, "
              f"first peak = {peak_height(r, lag, fs_eff):.2f}")
    ax1.set_xlabel("Lag (ms)")
    ax1.set_ylabel("Autocorrelation")
    ax1.set_title("(a) Segment length")
    ax1.set_ylim(-1.1, 1.6)
    ax1.legend(loc="upper center", ncol=3, fontsize=8)
    ax1.grid(alpha=0.3)

    # (b) Noise robustness
    snrs = [30, 20, 10, 5, 0, -5]
    print(f"\n[Pitch] noise robustness (reference f0 = {f_ref:.0f} Hz, "
          f"failures in %, {n_trials} trials) for SNR = {snrs} dB")
    for L in lengths:
        seg = cut(x, fs, (c - L / 2, c + L / 2))
        fail = [failure_rate(seg, fs, f_ref, s, n_trials, rng) for s in snrs]
        ax2.plot(snrs, fail, "o-", label=f"{1000 * L:.0f} ms")
        print(f"  {1000 * L:4.0f} ms : {[round(f) for f in fail]}")
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("Estimation failures (%)")
    ax2.set_title("(b) Robustness to noise")
    ax2.invert_xaxis()
    ax2.legend(title="Segment")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "study_pitch.png", dpi=150)


def study_rhythm(x, fs):
    seg_b = cut(x, fs, SEQ_B)
    settings = [
        ("Envelope smoothing", [(f"{ms} ms", dict(env_ms=ms)) for ms in (2, 10, 100)]),
        ("Mean removal", [("removed", dict(remove_mean=True)),
                          ("kept", dict(remove_mean=False))]),
        ("Estimator", [("biased (/N)", dict(unbiased=False)),
                       ("unbiased (/(N-k))", dict(unbiased=True))]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    print("[Rhythm] sequence B: note period / peak height")
    for ax, (title, curves) in zip(axes, settings):
        for label, kw in curves:
            period, r = estimate_rhythm(seg_b, fs, **kw)
            lags = np.arange(len(r)) / fs
            m = lags <= 1.5
            txt = "no peak" if period is None else f"{period:.3f} s"
            ax.plot(lags[m], r[m], label=f"{label} (period {txt})")
            if period is not None:
                print(f"  {title:20s} {label:20s}: {period:.3f} s, "
                      f"peak = {peak_height(r, period, fs):.2f}")
        ax.set_title(title)
        ax.set_xlabel("Lag (s)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Autocorrelation")
    fig.suptitle(f"Rhythm: influence of the parameters (sequence B, {SEQ_B[0]}-{SEQ_B[1]} s)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "study_rhythm.png", dpi=150)


# ----------------------------------------------------------------------------
# 4. INFORMATION EXTRACTED (with the chosen parameters)
# ----------------------------------------------------------------------------
def results(x, fs):
    fs_eff = fs * UPSAMPLE
    note = cut(x, fs, NOTE_SEGMENT)
    f0, lag, r = estimate_f0(note, fs)
    h0 = peak_height(r, lag, fs_eff)
    print(f"\n[Result] note {NOTE_SEGMENT} s : f0 = {f0:.0f} Hz "
          f"(lag = {1000 * lag:.3f} ms, peak = {h0:.2f}), "
          f"FFT cross-check = {fft_peak(note, fs):.0f} Hz")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    n_lag = int(fs_eff * 3 / 1000)
    ax = axes[0]
    ax.plot(1000 * np.arange(n_lag) / fs_eff, r[:n_lag])
    ax.plot(1000 * lag, h0, "ro")
    ax.annotate(f"lag = {1000 * lag:.2f} ms\nf0 = {f0:.0f} Hz",
                xy=(1000 * lag, h0), xytext=(0.9, 1.3),
                color="red", arrowprops=dict(arrowstyle="->", color="red"))
    ax.set_xlabel("Lag (ms)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title(f"Pitch: note {NOTE_SEGMENT[0]}-{NOTE_SEGMENT[1]} s")
    ax.set_ylim(-1.1, 1.7)
    ax.grid(alpha=0.3)

    for ax, name, seg in zip(axes[1:], ["B (short notes)", "C (long notes)"], [SEQ_B, SEQ_C]):
        period, rr = estimate_rhythm(cut(x, fs, seg), fs)
        lags = np.arange(len(rr)) / fs
        m = lags <= 2.0
        ax.plot(lags[m], rr[m])
        if period is None:
            print(f"[Result] sequence {name} {seg} s : no clear peak")
        else:
            h = peak_height(rr, period, fs)
            print(f"[Result] sequence {name} {seg} s : note period = {period:.3f} s "
                  f"({1 / period:.2f} notes/s), regularity (peak) = {h:.2f}")
            ax.plot(period, h, "ro")
            ax.annotate(f"period = {period:.3f} s", xy=(period, h),
                        xytext=(period + 0.15, 0.8),
                        color="red", arrowprops=dict(arrowstyle="->", color="red"))
        ax.set_xlabel("Lag (s)")
        ax.set_title(f"Rhythm: sequence {name}")
        ax.set_ylim(-0.8, 1.1)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "result_autocorr.png", dpi=150)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else wav_path
    x, fs, _, _ = read_mono(path)
    study_pitch(x, fs)     # Q2a
    study_rhythm(x, fs)    # Q2b
    results(x, fs)         # Q4 (with the parameters chosen in Q3)
    plt.show()