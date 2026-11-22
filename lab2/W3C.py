"""
    Step 1 - Influence of the STFT parameters (Question 2):
        stft_window_length.png : 4 window lengths (L = Lwin), same color scale
        stft_dft_length.png    : DFT length L with a fixed window length (zero-padding)
        stft_overlap.png       : 3 overlaps, zoom on a train of short notes

    Step 2 - Final spectrogram using the selected parameters (Questions 3 and 4):
        spectrogram.png : waveform + spectrogram (dB), 0 to Nyquist
"""

import sys

import numpy as np
import matplotlib.pyplot as plt

from W3A import read_mono, wav_path

NPERSEG = 1024        # Window length Lwin in samples (duration = NPERSEG / Fs)
N_FFT = None          # DFT length L; None = NPERSEG (no zero-padding)
OVERLAP = 0.75        # [1]: 75 % overlap is a typical choice in audio processing
EPS = 1e-12           # Prevents log10(0)
DYN_RANGE_DB = 70     # Displayed dynamic range below the maximum (color scale)
MAX_SYLLABLE_MS = 50  # [1]: time resolution should not exceed the shortest syllable (~50 ms)


def periodic_hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def stft(x, fs, nperseg=NPERSEG, overlap=OVERLAP, n_fft=N_FFT):

    n_fft = nperseg if n_fft is None else n_fft
    hop = max(1, int(round(nperseg * (1 - overlap))))  
    w = periodic_hann(nperseg)

    frames = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::hop]
    X = np.fft.rfft(frames * w, n=n_fft, axis=1)

    freqs = np.fft.rfftfreq(n_fft, d=1 / fs)
    times = (np.arange(frames.shape[0]) * hop + nperseg / 2) / fs

    amp = np.abs(X) / np.sum(w)
    if n_fft % 2 == 0:
        amp[:, 1:-1] *= 2
    else:
        amp[:, 1:] *= 2
    return freqs, times, amp.T


def to_db(amp):
    return 20 * np.log10(amp + EPS)


def describe_parameters(fs, nperseg, overlap, n_fft, n_samples):
    n_fft = nperseg if n_fft is None else n_fft
    hop = max(1, int(round(nperseg * (1 - overlap))))
    n_frames = 1 + (n_samples - nperseg) // hop
    win_ms = 1000 * nperseg / fs
    print(f"Window length Lwin    : {nperseg} samples = {win_ms:.1f} ms")
    print(f"DFT length L          : {n_fft} (bin spacing Fs/L = {fs / n_fft:.1f} Hz)")
    print(f"Overlap               : {100 * overlap:.0f} % (hop = {hop} samples = {1000 * hop / fs:.1f} ms)")
    print(f"Number of frames      : {n_frames}")
    ok = "OK" if win_ms <= MAX_SYLLABLE_MS else "too long"
    print(f"Window vs {MAX_SYLLABLE_MS} ms syllable [1] : {win_ms:.1f} ms -> {ok}")


def draw(ax, freqs, times, db, vmin, vmax):
    return ax.pcolormesh(times, freqs, db, vmin=vmin, vmax=vmax,
                         shading="auto", cmap="viridis", rasterized=True)


def plot_window_length_study(x, fs):
    lengths = [128, 512, 1024, 2048]
    results = {n: stft(x, fs, nperseg=n) for n in lengths}

    vmax = max(to_db(r[2]).max() for r in results.values())
    vmin = vmax - DYN_RANGE_DB

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), lengths):
        f, t, a = results[n]
        im = draw(ax, f, t, to_db(a), vmin, vmax)
        ax.set_title(f"Lwin = L = {n}  ({1000 * n / fs:.0f} ms, df = {fs / n:.1f} Hz)")
        ax.set_ylim(0, 8000)  # the useful band; the final figure goes to Nyquist

    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (Hz)")

    fig.suptitle("Influence of the window length (periodic Hann, 75 % overlap)")
    fig.tight_layout()
    fig.colorbar(im, ax=axes, label="Amplitude (dB, ref. 1)", shrink=0.9)
    fig.savefig("lab2/stft_window_length.png", dpi=150)


def plot_dft_length_study(x, fs, nperseg=512, t_start=4.3, t_end=6.8):
    dft_lengths = [nperseg, 4 * nperseg, 16 * nperseg]
    results = {L: stft(x, fs, nperseg=nperseg, n_fft=L) for L in dft_lengths}

    vmax = max(to_db(r[2]).max() for r in results.values())
    vmin = vmax - DYN_RANGE_DB

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, L in zip(axes, dft_lengths):
        f, t, a = results[L]
        m = (t >= t_start) & (t <= t_end)
        im = draw(ax, f, t[m], to_db(a)[:, m], vmin, vmax)
        ax.set_title(f"L = {L}  (bin spacing {fs / L:.1f} Hz)")
        ax.set_ylim(0, 8000)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")

    fig.suptitle(f"Influence of the DFT length L (Lwin = {nperseg}, 75 % overlap)")
    fig.tight_layout()
    fig.colorbar(im, ax=axes, label="Amplitude (dB, ref. 1)", shrink=0.9)
    fig.savefig("lab2/stft_dft_length.png", dpi=150)


def plot_overlap_study(x, fs, t_start=4.3, t_end=6.8):
    overlaps = [0.0, 0.5, 0.75]
    results = {o: stft(x, fs, overlap=o) for o in overlaps}

    vmax = max(to_db(r[2]).max() for r in results.values())
    vmin = vmax - DYN_RANGE_DB

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, o in zip(axes, overlaps):
        f, t, a = results[o]
        hop_ms = 1000 * max(1, int(round(NPERSEG * (1 - o)))) / fs
        im = draw(ax, f, t, to_db(a), vmin, vmax)
        ax.set_title(f"overlap = {100 * o:.0f} %  (hop = {hop_ms:.1f} ms)")
        ax.set_xlim(t_start, t_end)
        ax.set_ylim(0, 8000)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")

    fig.suptitle(f"Influence of the overlap (periodic Hann, Lwin = {NPERSEG})")
    fig.tight_layout()
    fig.colorbar(im, ax=axes, label="Amplitude (dB, ref. 1)", shrink=0.9)
    fig.savefig("lab2/stft_overlap.png", dpi=150)


def plot_spectrogram(x, fs):
    describe_parameters(fs, NPERSEG, OVERLAP, N_FFT, len(x))
    f, t, a = stft(x, fs)
    db = to_db(a)
    vmax = db.max()
    vmin = vmax - DYN_RANGE_DB

    t_signal = np.arange(len(x)) / fs
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 3]})
    ax1.plot(t_signal, x, linewidth=0.4)
    ax1.set_ylabel("Amplitude")
    ax1.set_ylim(-1, 1)
    ax1.grid(alpha=0.3)
    ax1.set_title(f"Waveform and spectrogram - periodic Hann window, "
                  f"Lwin = {NPERSEG}, overlap = {100 * OVERLAP:.0f} %")

    im = draw(ax2, f, t, db, vmin, vmax)
    ax2.set_ylim(0, fs / 2)   # 0 to Nyquist
    ax2.set_xlim(0, len(x) / fs)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Frequency (Hz)")

    fig.tight_layout()
    fig.colorbar(im, ax=[ax1, ax2], label="Amplitude (dB, ref. 1)", pad=0.01)
    fig.savefig("lab2/spectrogram.png", dpi=150)

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else wav_path
    x, fs, _, _ = read_mono(path)

    # Step 1: influence of the parameters (Question 2)
    plot_window_length_study(x, fs)
    plot_dft_length_study(x, fs)
    plot_overlap_study(x, fs)

    # Step 2: final spectrogram with the selected parameters (Questions 3 and 4)
    plot_spectrogram(x, fs)
    plt.show()