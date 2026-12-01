
"""
W4A - Sliding-frame analysis and feature extraction on audio signals

Reuses read_mono() and wav_path from lab2/W3A.py.

Steps:
1. Load the audio signal and sampling frequency using read_mono() and wav_path
2. Remove DC offset and slice the signal into overlapping sliding frames (WIN_MS, OVERLAP)
3. Compute frame-level features (peak amplitude, RMS, and short-time energy)
4. Detect active segments using a threshold on the RMS feature
5. Plot the waveform, features, and detected segments, then save the figure
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Ensure project root is on sys.path so lab2 can be imported when run directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

FIG_DIR = Path(__file__).resolve().parent / "W4A_Figures"
FIG_DIR.mkdir(exist_ok=True)

from lab2.W3A import read_mono, wav_path

# Frame duration in milliseconds, overlap ratio (0 to 1), and RMS detection threshold
WIN_MS = 30.0
OVERLAP = 0.75
THRESHOLD = 0.05


def sliding_frames(x, fs, win_ms=WIN_MS, overlap=OVERLAP):
    """Splits 1D signal x into overlapping frames and returns (frames, center_times_in_s)."""
    # Convert window length from ms to samples, ensuring at least 1 sample
    nperseg = max(1, int(round(fs * win_ms / 1000.0)))
    # Step size in samples between consecutive frames
    hop = max(1, int(round(nperseg * (1.0 - overlap))))

    # Create a sliding window view without copying data, then step by hop
    frames = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::hop]
    # Center timestamp (in seconds) of each frame
    times = (np.arange(frames.shape[0]) * hop + nperseg / 2.0) / fs
    return frames, times


def compute_features(frames):
    """Computes peak amplitude, RMS, and short-time energy for each frame."""
    peak = np.max(np.abs(frames), axis=1)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    energy = np.sum(frames ** 2, axis=1)
    return peak, rms, energy


def detect_segments(times, metric, threshold):
    """Returns a list of (start_time, end_time) tuples where metric >= threshold."""
    active = metric >= threshold
    segments = []
    start = None

    # Track contiguous active intervals across frame timestamps
    for t, is_act in zip(times, active):
        if is_act and start is None:
            start = t
        elif not is_act and start is not None:
            segments.append((start, t))
            start = None

    # Close the final segment if the signal is still active at the end
    if start is not None:
        segments.append((start, times[-1]))

    return segments


def plot_detection(x, fs, win_ms=WIN_MS, overlap=OVERLAP, threshold=THRESHOLD):
    """Computes features, detects active segments, prints summary, and plots/saves figure."""
    frames, times = sliding_frames(x, fs, win_ms=win_ms, overlap=overlap)
    peak, rms, energy = compute_features(frames)
    t_sig = np.arange(len(x)) / fs

    # Detect segments using RMS and print start/end timestamps and durations
    segments = detect_segments(times, rms, threshold)
    print(f"Detected segments (RMS >= {threshold}): {len(segments)}")
    for idx, (s, e) in enumerate(segments, 1):
        print(f"  {idx}: {s:.3f} s -> {e:.3f} s ({e - s:.3f} s)")

    # Build 4 stacked subplots sharing the time axis
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)

    # Top subplot: full waveform with highlighted detected segments
    axes[0].plot(t_sig, x, linewidth=0.4)
    for s, e in segments:
        axes[0].axvspan(s, e, color="orange", alpha=0.25)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1, 1)
    axes[0].grid(alpha=0.3)

    # Second subplot: frame peak amplitude and threshold line
    axes[1].plot(times, peak, linewidth=0.8)
    axes[1].axhline(threshold, color="red", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Peak")
    axes[1].grid(alpha=0.3)

    # Third subplot: frame RMS and detection threshold line
    axes[2].plot(times, rms, linewidth=0.8)
    axes[2].axhline(threshold, color="red", linestyle="--", linewidth=0.8)
    axes[2].set_ylabel("RMS")
    axes[2].grid(alpha=0.3)

    # Bottom subplot: short-time energy and time axis
    axes[3].plot(times, energy, linewidth=0.8)
    axes[3].set_ylabel("Short-time energy")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_xlim(0, t_sig[-1])
    axes[3].grid(alpha=0.3)

    # Save and display the graph
    fig.tight_layout()
    plt.savefig(FIG_DIR / "w4a_detection.png")
    plt.show()


if __name__ == "__main__":
    # Use the file path provided in the terminal, or the default WAV file from W3A
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else wav_path
    x, fs, _, _ = read_mono(path)

    # Remove DC offset before frame analysis
    x = x - np.mean(x)
    plot_detection(x, fs)