import numpy as np


LOW_HZ = 350.0
HIGH_HZ = 6500.0
NUM_TAPS = 1025


def bandpass_coefficients(fs):
    if not np.isfinite(fs) or fs <= 2 * HIGH_HZ:
        raise ValueError(f"Sampling rate must be greater than {2 * HIGH_HZ:g} Hz")

    n = np.arange(NUM_TAPS) - (NUM_TAPS - 1) / 2
    high = 2 * HIGH_HZ / fs * np.sinc(2 * HIGH_HZ * n / fs)
    low = 2 * LOW_HZ / fs * np.sinc(2 * LOW_HZ * n / fs)
    coefficients = (high - low) * np.hanning(NUM_TAPS)
    center_hz = (LOW_HZ + HIGH_HZ) / 2
    gain = np.abs(np.sum(coefficients * np.exp(-2j * np.pi * center_hz * n / fs)))
    return coefficients / gain


def preprocess_signal(signal, fs):
    samples = np.asarray(signal, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Signal must be a non-empty, finite mono array")
    coefficients = bandpass_coefficients(fs)
    centered = samples - np.mean(samples)
    filtered = np.convolve(centered, coefficients, mode="full")
    delay = (len(coefficients) - 1) // 2
    return filtered[delay:delay + len(samples)]
