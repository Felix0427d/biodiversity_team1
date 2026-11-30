"""
W4C - Bird activity detection from a spectrogram.

Creates parameter-comparison plots for the STFT, then detects spectro-temporal
activity relative to the median spectrum in each frequency bin.
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lab2.W3A import read_mono

DEFAULT_AUDIO = ROOT_DIR / "Bird songs" / "mystère5.wav"
OUTPUT_DIR = Path(__file__).resolve().parent / "W4C_Figures"

NPERSEG = 1024
N_FFT = 1024
OVERLAP = 0.75
WINDOW = "hann"

# The annotated call in mystère5.wav is concentrated around 350-650 Hz.
BAND_MIN_HZ = 350.0
BAND_MAX_HZ = 650.0
EXCESS_DB = 8.0
MIN_LEVEL_DB = -90.0
MIN_ACTIVE_BINS = 3
MERGE_GAP_SECONDS = 0.08
MIN_SEGMENT_SECONDS = 0.04
DYNAMIC_RANGE_DB = 70.0
EPS = 1e-12


def make_window(name: str, length: int) -> np.ndarray:
    """Return a periodic window suitable for frame-based spectral analysis."""
    if name == "rectangular":
        return np.ones(length)
    if name == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)
    if name == "hamming":
        return np.hamming(length + 1)[:-1]
    if name == "blackman":
        return np.blackman(length + 1)[:-1]
    raise ValueError(f"Unknown window: {name}")


def compute_spectrogram(
    x: np.ndarray,
    fs: int,
    nperseg: int = NPERSEG,
    overlap: float = OVERLAP,
    n_fft: int = N_FFT,
    window: str = WINDOW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frequencies, frame-center times, and one-sided linear amplitudes."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if nperseg < 2 or nperseg > len(x):
        raise ValueError("nperseg must be at least 2 and no longer than the signal")
    if n_fft < nperseg:
        raise ValueError("n_fft must be greater than or equal to nperseg")

    hop = max(1, int(round(nperseg * (1 - overlap))))
    frames = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::hop]
    win = make_window(window, nperseg)
    spectrum = np.fft.rfft(frames * win, n=n_fft, axis=1)

    amplitude = np.abs(spectrum) / np.sum(win)
    if n_fft % 2 == 0:
        amplitude[:, 1:-1] *= 2
    else:
        amplitude[:, 1:] *= 2

    frequencies = np.fft.rfftfreq(n_fft, d=1 / fs)
    times = (np.arange(len(frames)) * hop + nperseg / 2) / fs
    return frequencies, times, amplitude.T


def amplitude_to_db(amplitude: np.ndarray) -> np.ndarray:
    return 20 * np.log10(amplitude + EPS)


def detect_activity(
    frequencies: np.ndarray,
    times: np.ndarray,
    amplitude: np.ndarray,
    duration: float,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Detect frames with several frequency bins above their local noise floor."""
    db = amplitude_to_db(amplitude)
    band = (frequencies >= BAND_MIN_HZ) & (frequencies <= BAND_MAX_HZ)
    if not np.any(band):
        raise ValueError("The detection frequency band contains no FFT bins")

    band_db = db[band]
    noise_floor = np.median(band_db, axis=1, keepdims=True)
    above_floor = (band_db >= noise_floor + EXCESS_DB) & (band_db >= MIN_LEVEL_DB)
    active_bin_count = np.count_nonzero(above_floor, axis=0)
    active = active_bin_count >= MIN_ACTIVE_BINS

    hop_seconds = float(np.median(np.diff(times))) if len(times) > 1 else duration
    max_gap_frames = int(round(MERGE_GAP_SECONDS / hop_seconds))
    min_duration_frames = max(1, int(math.ceil(MIN_SEGMENT_SECONDS / hop_seconds)))
    active = merge_short_gaps(active, max_gap_frames)
    segments = frames_to_segments(
        times, active, hop_seconds, duration, min_duration_frames
    )
    return active_bin_count, segments


def merge_short_gaps(active: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Fill inactive gaps no longer than max_gap_frames."""
    merged = active.copy()
    i = 0
    while i < len(merged):
        if merged[i]:
            i += 1
            continue
        start = i
        while i < len(merged) and not merged[i]:
            i += 1
        if start > 0 and i < len(merged) and i - start <= max_gap_frames:
            merged[start:i] = True
    return merged


def frames_to_segments(
    times: np.ndarray,
    active: np.ndarray,
    hop_seconds: float,
    duration: float,
    min_duration_frames: int,
) -> list[tuple[float, float]]:
    """Convert active STFT frames to start/end times and discard tiny events."""
    segments = []
    indices = np.flatnonzero(active)
    if len(indices) == 0:
        return segments

    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    half_hop = hop_seconds / 2
    for group in groups:
        if len(group) < min_duration_frames:
            continue
        start = max(0.0, float(times[group[0]] - half_hop))
        end = min(duration, float(times[group[-1]] + half_hop))
        if end > start:
            segments.append((start, end))
    return segments


def study_spectrogram_parameters(
    x: np.ndarray, fs: int, output_dir: Path
) -> None:
    """Save controlled comparisons for window length, FFT size, overlap, and window."""
    study_x = x[: min(len(x), int(15 * fs))]
    studies = [
        (
            "window_length",
            "Window length (Hann, 75% overlap)",
            [
                (512, 512, 0.75, "hann", "512 samples"),
                (1024, 1024, 0.75, "hann", "1024 samples"),
                (2048, 2048, 0.75, "hann", "2048 samples"),
            ],
        ),
        (
            "fft_length",
            "FFT length (512-sample Hann window, 75% overlap)",
            [
                (512, 512, 0.75, "hann", "NFFT = 512"),
                (512, 1024, 0.75, "hann", "NFFT = 1024"),
                (512, 2048, 0.75, "hann", "NFFT = 2048"),
            ],
        ),
        (
            "overlap",
            "Overlap (1024-sample Hann window)",
            [
                (1024, 1024, 0.0, "hann", "0%"),
                (1024, 1024, 0.5, "hann", "50%"),
                (1024, 1024, 0.75, "hann", "75%"),
            ],
        ),
        (
            "window_type",
            "Window type (1024 samples, 75% overlap)",
            [
                (1024, 1024, 0.75, "rectangular", "Rectangular"),
                (1024, 1024, 0.75, "hann", "Hann"),
                (1024, 1024, 0.75, "hamming", "Hamming"),
                (1024, 1024, 0.75, "blackman", "Blackman"),
            ],
        ),
    ]

    for filename, title, configurations in studies:
        results = []
        maximum_db = -np.inf
        for nperseg, n_fft, overlap, window, label in configurations:
            frequencies, times, amplitude = compute_spectrogram(
                study_x, fs, nperseg, overlap, n_fft, window
            )
            db = amplitude_to_db(amplitude)
            maximum_db = max(maximum_db, float(db.max()))
            results.append((frequencies, times, db, label, n_fft, fs))

        rows = math.ceil(len(results) / 2)
        fig, axes = plt.subplots(
            rows, 2, figsize=(13, 4.5 * rows), squeeze=False, sharex=True, sharey=True
        )
        vmin = maximum_db - DYNAMIC_RANGE_DB
        vmax = maximum_db
        image = None
        for ax, (frequencies, times, db, label, n_fft, sample_rate) in zip(
            axes.flat, results
        ):
            image = ax.pcolormesh(
                times,
                frequencies,
                db,
                shading="auto",
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                rasterized=True,
            )
            ax.set_title(
                f"{label} | Δf = {sample_rate / n_fft:.1f} Hz"
            )
            ax.set_ylim(0, min(10000, fs / 2))
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")

        for ax in axes.flat[len(results):]:
            ax.set_visible(False)
        fig.suptitle(f"{title} — first 15 seconds, common dB scale")
        fig.tight_layout()
        fig.colorbar(image, ax=axes.ravel().tolist(), label="Amplitude (dB)")
        fig.savefig(output_dir / f"w4c_{filename}.png", dpi=150)
        plt.close(fig)


def plot_detection(
    x: np.ndarray,
    fs: int,
    frequencies: np.ndarray,
    times: np.ndarray,
    amplitude: np.ndarray,
    active_bin_count: np.ndarray,
    segments: list[tuple[float, float]],
    output_dir: Path,
    audio_path: Path,
) -> None:
    duration = len(x) / fs
    db = amplitude_to_db(amplitude)
    fig, axes = plt.subplots(
        4, 1, figsize=(14, 12), sharex=True,
        gridspec_kw={"height_ratios": [1, 3, 1.4, 1]},
    )

    display_step = max(1, len(x) // 100_000)
    signal_times = np.arange(0, len(x), display_step) / fs
    axes[0].plot(signal_times, x[::display_step], linewidth=0.4)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1, 1)
    axes[0].grid(alpha=0.3)
    axes[0].set_title(f"Bird activity detection — {audio_path.name}")

    image = axes[1].pcolormesh(
        times,
        frequencies,
        db,
        shading="auto",
        cmap="viridis",
        vmin=float(db.max() - DYNAMIC_RANGE_DB),
        vmax=float(db.max()),
        rasterized=True,
    )
    axes[1].set_ylim(0, min(8000, fs / 2))
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_title("Full-band spectrogram; red spans show detected events")
    axes[1].grid(alpha=0.15)
    for start, end in segments:
        axes[1].axvspan(start, end, color="red", alpha=0.18)

    axes[2].pcolormesh(
        times,
        frequencies,
        db,
        shading="auto",
        cmap="viridis",
        vmin=float(db.max() - DYNAMIC_RANGE_DB),
        vmax=float(db.max()),
        rasterized=True,
    )
    axes[2].set_ylim(max(0, BAND_MIN_HZ - 150), min(BAND_MAX_HZ + 150, fs / 2))
    axes[2].set_ylabel("Frequency (Hz)")
    axes[2].set_title(
        f"Detection-band detail ({BAND_MIN_HZ:.0f}-{BAND_MAX_HZ:.0f} Hz)"
    )
    axes[2].grid(alpha=0.15)
    for start, end in segments:
        axes[2].axvspan(start, end, color="red", alpha=0.18)

    axes[3].plot(times, active_bin_count, linewidth=0.8)
    axes[3].axhline(
        MIN_ACTIVE_BINS, color="red", linestyle="--",
        label=f"Detection threshold: {MIN_ACTIVE_BINS} bins",
    )
    axes[3].set_ylabel("Active bins")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_xlim(0, duration)
    axes[3].grid(alpha=0.3)
    axes[3].legend()

    fig.tight_layout()
    fig.colorbar(image, ax=axes[1:3], label="Amplitude (dB)")
    output_path = output_dir / "w4c_detection.png"
    fig.savefig(output_path, dpi=150)
    print(f"Detection plot saved to: {output_path}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Study STFT parameters and detect bird activity in a WAV file."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DEFAULT_AUDIO,
        help=f"WAV file to analyze (default: {DEFAULT_AUDIO})",
    )
    args = parser.parse_args()

    x, fs, bits, channels = read_mono(args.file)
    x = x - np.mean(x)
    duration = len(x) / fs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"File: {args.file}")
    print(f"Sampling rate: {fs} Hz | bit depth: {bits} | channels: {channels}")
    print(f"Duration: {duration:.2f} s")
    print(
        f"Detection settings: Hann, window={NPERSEG}, FFT={N_FFT}, "
        f"overlap={OVERLAP:.0%}, band={BAND_MIN_HZ:.0f}-{BAND_MAX_HZ:.0f} Hz"
    )
    print(
        f"Bin excess threshold: {EXCESS_DB:.1f} dB; "
        f"minimum active bins: {MIN_ACTIVE_BINS}"
    )

    study_spectrogram_parameters(x, fs, OUTPUT_DIR)
    frequencies, times, amplitude = compute_spectrogram(
        x, fs, NPERSEG, OVERLAP, N_FFT, WINDOW
    )
    active_bin_count, segments = detect_activity(
        frequencies, times, amplitude, duration
    )

    if segments:
        print(f"Detected {len(segments)} candidate segment(s):")
        for index, (start, end) in enumerate(segments, start=1):
            segment_frames = (times >= start) & (times <= end)
            mean_amplitude = np.mean(amplitude[:, segment_frames], axis=1)
            band = (frequencies >= BAND_MIN_HZ) & (frequencies <= BAND_MAX_HZ)
            peak_frequency = frequencies[band][np.argmax(mean_amplitude[band])]
            print(
                f"  {index:02d}: {start:.2f}-{end:.2f} s "
                f"({end - start:.2f} s), dominant frequency "
                f"about {peak_frequency:.0f} Hz"
            )
    else:
        print("No candidate segments detected; adjust the detection settings.")

    plot_detection(
        x, fs, frequencies, times, amplitude, active_bin_count,
        segments, OUTPUT_DIR, args.file,
    )


if __name__ == "__main__":
    main()
