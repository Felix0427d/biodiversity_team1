"""
W3B - Frequency-domain analysis of a WAV file (amplitude vs frequency, FFT)

Reuses read_mono() from W3A.py (reading, mono conversion, normalization [-1, 1]).

Produces:
    Step 1 - Parameter comparison (Question 2):
        window_comparison_zoom.png : 4 windows, zoom around the dominant peak

    Step 2 - Final spectra using the selected parameters (Question 3):
        linear_spectrum.png : amplitude (linear) vs frequency, from 0 to Nyquist
        spectrum_dB.png     : amplitude (dB) vs frequency, from 0 to Nyquist
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from W3A import read_mono, wav_path


# ---------------------------------------------------------------------------
# Selected FFT parameters (see justification in the report)
# ---------------------------------------------------------------------------
WINDOW = "hann"       # Window applied to the signal before the FFT
N_FFT = None          # None = signal length (no zero-padding)
REMOVE_DC = True      # Removes the mean value (DC component)
EPS = 1e-12            # Prevents log10(0)


def get_window(name, n):
    windows = {
        "rectangular": np.ones(n),
        "hann": np.hanning(n),
        "hamming": np.hamming(n),
        "blackman": np.blackman(n),
    }
    return windows[name]


def compute_spectrum(x, fs, window=WINDOW, n_fft=N_FFT, remove_dc=REMOVE_DC):
    n = len(x)
    if remove_dc:
        x = x - np.mean(x)

    w = get_window(window, n)
    n_fft = n if n_fft is None else n_fft

    X = np.fft.rfft(x * w, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1 / fs)

    amp = np.abs(X) / np.sum(w)
    if n_fft % 2 == 0:
        amp[1:-1] *= 2  
    else:
        amp[1:] *= 2  

    amp_db = 20 * np.log10(amp + EPS) 
    return freqs, amp, amp_db


def describe_parameters(x, fs, n_fft=N_FFT):
    n = len(x)
    n_fft = n if n_fft is None else n_fft
    print(f"Sampling frequency (Fs)       : {fs} Hz")
    print(f"Nyquist frequency              : {fs / 2:.0f} Hz")
    print(f"Number of samples              : {n}")
    print(f"FFT length (N_FFT)              : {n_fft}")
    print(f"Resolution df = Fs/N_FFT        : {fs / n_fft:.4f} Hz")
    print(f"Window                          : {WINDOW}")


def peak_summary(freqs, amp, amp_db, fmin=500.0):
    mask = freqs >= fmin
    i = np.argmax(amp[mask])
    f_peak = freqs[mask][i]
    print(f"Dominant peak (> {fmin:.0f} Hz) : {f_peak:.1f} Hz, "
          f"amplitude {amp[mask][i]:.4f} ({amp_db[mask][i]:.1f} dB)")


def plot_spectra(path):
    x, fs, bits, n_channels = read_mono(path)
    nyq = fs / 2

    describe_parameters(x, fs)
    freqs, amp, amp_db = compute_spectrum(x, fs)
    peak_summary(freqs, amp, amp_db)

    # --- 1) Linear amplitude vs frequency ----------------------------------
    plt.figure(figsize=(12, 4))
    plt.plot(freqs, amp, linewidth=0.6)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude (linear)")
    plt.title(f"Amplitude spectrum (linear) - {WINDOW} window, Fs = {fs} Hz")
    plt.xlim(0, nyq)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("lab2/linear_spectrum.png", dpi=150)

    # --- 2) Amplitude in dB vs frequency ------------------------------------
    plt.figure(figsize=(12, 4))
    plt.plot(freqs, amp_db, linewidth=0.6)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude (dB, ref. 1)")
    plt.title(f"lab2/Amplitude spectrum (dB) - {WINDOW} window, Fs = {fs} Hz")
    plt.xlim(0, nyq)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("lab2/spectrum_dB.png", dpi=150)

    return x, fs


def plot_window_study(x, fs):
    """Question 2: 4 windows, one plot per window, zoom around the dominant peak."""

    # "No window" = rectangular window (multiplication by 1)
    names = ["rectangular", "hann", "hamming", "blackman"]
    labels = {
        "rectangular": "Rectangular (no window)",
        "hann": "Hann",
        "hamming": "Hamming",
        "blackman": "Blackman",
    }

    spectra = {n: compute_spectrum(x, fs, window=n) for n in names}

    # Percentile: ignores the 0 Hz bin (approximately -240 dB after mean removal)
    ymin = min(np.percentile(s[2], 0.1) for s in spectra.values()) - 5
    ymax = max(s[2].max() for s in spectra.values())

    # --- Zoom around the dominant peak, one plot per window -----------------
    f0, a0 = spectra["hann"][0], spectra["hann"][1]
    f_peak = f0[np.argmax(np.where(f0 >= 500, a0, 0))]
    half = 150  # Hz on either side of the peak

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), names):
        f, _, a_db = spectra[n]
        m = (f >= f_peak - half) & (f <= f_peak + half)
        ax.plot(f[m], a_db[m], linewidth=0.8)
        ax.set_title(labels[n])
        ax.set_xlim(f_peak - half, f_peak + half)
        ax.set_ylim(ymin, ymax + 5)
        ax.grid(alpha=0.3)

    for ax in axes[1]:
        ax.set_xlabel("Frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Amplitude (dB)")

    fig.suptitle(f"Zoom around the dominant peak ({f_peak:.0f} Hz) - ±{half} Hz")
    fig.tight_layout()
    fig.savefig("lab2/window_comparison_zoom.png", dpi=150)

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else wav_path
    x, fs, _, _ = read_mono(path)

    # Step 1: compare parameters (Question 2)
    plot_window_study(x, fs)

    # Step 2: final spectra using the selected parameters (Question 3)
    plot_spectra(path)
    plt.show()