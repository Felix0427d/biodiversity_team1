"""
W4D - Score d'autocorrelation et score de correlation des evenements de 'sitelle torchepot'
par rapport aux evenements de 'sitelle_03'.

N'utilise que les fonctions des codes de base (inchanges) :
  - lab3/W4A.py : sliding_frames, compute_features, detect_segments  (detection par seuil RMS)
  - lab3/W4B.py : estimate_f0, peak_height, estimate_rhythm          (autocorrelation)
  - lab2/W3B.py : compute_spectrum                                   (spectre d'un evenement)

Pour chaque evenement detecte dans sitelle torchepot :
  - autocorr_score : hauteur du 1er pic d'autocorrelation (W4B) -> 1 = signal tres periodique
  - f0             : hauteur du son deduite de ce pic
  - corr_score     : meilleure correlation (Pearson) entre le SPECTRE (dB, W3B) de l'evenement
                     et le spectre de chaque evenement de sitelle_03 -> -1..1
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR, ROOT_DIR / "lab2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lab2.W3A import read_mono
from W3B import compute_spectrum
from W4A import sliding_frames, compute_features, detect_segments, THRESHOLD
from W4B import estimate_f0, peak_height, estimate_rhythm, UPSAMPLE

TARGET = ROOT_DIR / "Bird songs" / "sitelle torchepot.wav"
REFERENCE = ROOT_DIR / "Bird songs" / "sitelle_03.wav"
OUT_DIR = Path(__file__).resolve().parent / "W4D_Figures"

BAND = (1500.0, 6500.0)   # bande comparee (Hz)
GRID_STEP = 20.0          # pas de la grille de frequences commune (Hz)


def detect_events(path):
    """Evenements = segments dont le RMS (trames de 30 ms) depasse THRESHOLD (W4A)."""
    x, fs, _, _ = read_mono(path)
    x = x - np.mean(x)
    frames, times = sliding_frames(x, fs)
    _, rms, _ = compute_features(frames)
    segments = detect_segments(times, rms, THRESHOLD)
    return x, fs, segments


def event_spectrum(x, fs, segment):
    """Spectre (dB, W3B) de l'evenement sur la bande BAND, grille de frequences commune
    (permet de comparer des fichiers de frequences d'echantillonnage differentes)."""
    seg = x[int(segment[0] * fs):int(segment[1] * fs)]
    freqs, _, amp_db = compute_spectrum(seg, fs)
    grid = np.arange(BAND[0], min(BAND[1], fs / 2), GRID_STEP)
    return grid, np.interp(grid, freqs, amp_db)


def spectrum_corr(a, b):
    """Correlation de Pearson entre deux spectres (sur leur bande commune)."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float(np.corrcoef(a, b)[0, 1])


def plot_best_match(xt, fst, xr, fsr, seg_t, seg_r, spec_t, spec_r, matrix):
    """Montre la paire d'evenements dont les spectres sont les plus correles."""
    i, j = np.unravel_index(np.argmax(matrix), matrix.shape)
    grid_t, st = spec_t[i]
    grid_r, sr = spec_r[j]

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2)
    for k, (x, fs, seg, name) in enumerate(((xt, fst, seg_t[i], TARGET.name),
                                            (xr, fsr, seg_r[j], REFERENCE.name))):
        ax = fig.add_subplot(gs[0, k])
        sig = x[int(seg[0] * fs):int(seg[1] * fs)]
        ax.plot(np.arange(len(sig)) / fs + seg[0], sig, lw=0.5)
        ax.set_title(f"{name} - evenement ({seg[0]:.2f}-{seg[1]:.2f} s)")
        ax.set_xlabel("Temps (s)")
        ax.set_ylabel("Amplitude")

    ax = fig.add_subplot(gs[1, :])
    ax.plot(grid_t, st, label=f"{TARGET.name} - evenement {i + 1}")
    ax.plot(grid_r, sr, label=f"{REFERENCE.name} - evenement {j + 1}", alpha=0.8)
    ax.set_xlabel("Frequence (Hz)")
    ax.set_ylabel("Amplitude (dB)")
    ax.set_title("Spectres des deux evenements")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(f"Meilleure correlation des spectres = {matrix[i, j]:.2f}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "w4d_best_match.png", dpi=150)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    xt, fst, seg_t = detect_events(TARGET)
    xr, fsr, seg_r = detect_events(REFERENCE)
    print(f"{TARGET.name}: {len(seg_t)} evenements | {REFERENCE.name}: {len(seg_r)} evenements")

    period_t, _ = estimate_rhythm(xt, fst)
    period_r, _ = estimate_rhythm(xr, fsr)
    print(f"Rythme (W4B) : {TARGET.name} {period_t:.3f} s | {REFERENCE.name} {period_r:.3f} s")

    spec_t = [event_spectrum(xt, fst, s) for s in seg_t]
    spec_r = [event_spectrum(xr, fsr, s) for s in seg_r]
    matrix = np.array([[spectrum_corr(a[1], b[1]) for b in spec_r] for a in spec_t])

    rows = []
    for i, (s, e) in enumerate(seg_t):
        f0, period, r = estimate_f0(xt[int(s * fst):int(e * fst)], fst)
        score = 0.0 if f0 is None else float(peak_height(r, period, fst * UPSAMPLE))
        rows.append(dict(event=i + 1, start=s, end=e, f0_hz=f0 or 0.0, autocorr_score=score,
                         corr_score=float(matrix[i].max()), best_ref_event=int(matrix[i].argmax()) + 1))
        print(f"{i + 1:02d} {s:6.2f}-{e:6.2f} s  f0 = {rows[-1]['f0_hz']:.0f} Hz  "
              f"autocorr = {score:.2f}  correlation = {rows[-1]['corr_score']:.2f} "
              f"(evenement {rows[-1]['best_ref_event']} de sitelle_03)")

    with open(OUT_DIR / "w4d_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
                     for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    im = ax1.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax1.set_xticks(range(len(seg_r)))
    ax1.set_xticklabels([f"{(s + e) / 2:.1f}" for s, e in seg_r], rotation=60)
    ax1.set_yticks(range(len(seg_t)))
    ax1.set_yticklabels([f"{i + 1} ({(s + e) / 2:.1f} s)" for i, (s, e) in enumerate(seg_t)])
    ax1.set_xlabel(f"{REFERENCE.name} - centre de l'evenement (s)")
    ax1.set_ylabel(f"{TARGET.name} - evenement")
    ax1.set_title("Correlation des spectres")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax1.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax1)

    centres = [(r["start"] + r["end"]) / 2 for r in rows]
    ax2.plot(centres, [r["autocorr_score"] for r in rows], "o-", label="score d'autocorrelation")
    ax2.plot(centres, [r["corr_score"] for r in rows], "s-", label="score de correlation vs sitelle_03")
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Temps (s)")
    ax2.set_ylabel("Score")
    ax2.set_title("Scores par evenement")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "w4d_scores.png", dpi=150)

    plot_best_match(xt, fst, xr, fsr, seg_t, seg_r, spec_t, spec_r, matrix)
    plt.show()


if __name__ == "__main__":
    main()
