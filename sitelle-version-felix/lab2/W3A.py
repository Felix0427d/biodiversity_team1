
"""
W3A - Time-domain representation of a WAV file (amplitude vs time)

Reuses the decode() function from lab1/wav_info.py (sessions 1 and 2).

Steps:
    1. Read the WAV file using wave and decode the bytes using decode()
    2. Convert the audio signal to mono (average of the channels, same approach as in S1)
    3. Normalize the amplitude between -1 and 1
    4. Build the real-time axis: t = n / Fs
    5. Plot and save the graph
"""

import sys
import wave
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Allows importing lab1/wav_info.py even when running this script directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab1.wav_info import decode

wav_path = Path(__file__).parent / ".." / "Bird songs" / "sitelle torchepot.wav"


def read_mono(path):
    """Reads a WAV file and returns (normalized mono signal in [-1, 1], Fs, bits, channels)."""
    with wave.open(str(path), "rb") as w:
        params = w.getparams()
        samples = decode(w.readframes(params.nframes), params.sampwidth)

    if params.nchannels > 1:
        # Average the channels to obtain a mono signal
        samples = samples.reshape(-1, params.nchannels).mean(axis=1)

    if params.sampwidth == 1:
        # 8-bit audio: unsigned values (0-255) -> recenter around zero
        samples = samples - 128.0

    full_scale = float(2 ** (params.sampwidth * 8 - 1))
    return samples / full_scale, params.framerate, params.sampwidth * 8, params.nchannels


def plot_waveform(path, out_png="lab2/waveform.png"):
    x, fs, bits, n_channels = read_mono(path)

    # Real-time axis: the time of sample n is n / Fs
    t = np.arange(len(x)) / fs
    duration = len(x) / fs

    # Display useful audio metadata
    print(f"File name       : {Path(path).name}")
    print(f"Sampling rate   : {fs} Hz")
    print(f"Bit depth       : {bits} bits")
    print(f"Original channels: {n_channels}")
    print(f"Frames          : {len(x)}")
    print(f"Duration        : {duration:.3f} s")
    print(f"Maximum amplitude: {np.max(np.abs(x)):.3f}")
    print(f"RMS amplitude   : {np.sqrt(np.mean(x ** 2)):.3f}")

    # Plot the waveform
    plt.figure(figsize=(12, 4))
    plt.plot(t, x, linewidth=0.5)
    plt.xlabel("Time (s)")
    plt.ylabel("Normalized amplitude")
    plt.title(f"Amplitude vs time - Fs = {fs} Hz, duration = {duration:.3f} s")
    plt.ylim(-1, 1)
    plt.xlim(0, duration)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save and display the graph
    plt.savefig(out_png, dpi=150)
    plt.show()


if __name__ == "__main__":
    # Use the file path provided in the terminal, or the default WAV file
    path = sys.argv[1] if len(sys.argv) > 1 else wav_path
    plot_waveform(path)
