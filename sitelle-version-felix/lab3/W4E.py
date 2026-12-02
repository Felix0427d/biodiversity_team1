"""
W4E - Comparaison de 'sitelle torchepot' avec tous les autres chants.

Deux scores sur 1 sont calcules par rapport a la sitelle torchepot (valeurs negatives ramenees a 0).

  1. SCORE SPECTRE : correlation de Pearson entre les spectres (dB, W3B) de l'evenement de plus
     haute amplitude de chaque chant (detection RMS de W4A, via W4D).

  2. SCORE MOTIFS TEMPORELS : a quel point les chants se ressemblent DANS LE TEMPS.
       - motif  : ressemblance locale des enveloppes d'amplitude des deux chants. Le chant de
                  reference est decoupe en fenetres de 3 s (les plus riches en son) ; chaque fenetre est
                  cherchee dans l'autre chant (correlation croisee normalisee, toutes positions).
                  Score = moyenne des meilleures correlations : eleve si les memes successions de
                  cris et de silences se retrouvent, quel que soit l'endroit du chant.
       - rythme : similarite des autocorrelations de l'enveloppe (W4B) sur des retards de 0.2 a
                  1.5 s : correlation de Pearson (tolerance de 0.05 s sur les pics) x rapport des
                  forces de periodicite -> compare la cadence (espacement et regularite des cris).
     Score motifs = moyenne de ces deux sous-scores.

La moyenne finale entre score spectre et score motifs se fera ensuite.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

from W4D import ROOT_DIR, detect_events, event_spectrum, spectrum_corr
from W4B import estimate_rhythm, envelope, RHYTHM_RANGE

SONGS_DIR = ROOT_DIR / "Bird songs"
REFERENCE = "sitelle torchepot"
OUT_DIR = Path(__file__).resolve().parent / "W4E_Figures"

ENV_MS = 20.0       # lissage de l'enveloppe du chant (ms)
ENV_RATE = 100.0    # frequence d'echantillonnage commune des enveloppes (Hz)
PAD = 0.1           # marge autour du premier / dernier evenement (s)
WIN = 3.0           # duree des fenetres comparees pour les motifs (s)
HOP = 0.25          # pas entre les fenetres du chant de reference (s)
ACTIVE = 0.5        # fenetre comparee si son energie moyenne >= ACTIVE x celle de la meilleure fenetre
LAG_STEP = 0.005    # pas des retards compares pour le rythme (s)
MAX_SHIFT = 0.05    # tolerance sur la position des pics d'autocorrelation (s)


def clip01(v):
    return 0.0 if v is None or np.isnan(v) else float(min(1.0, max(0.0, v)))


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def rhythm_similarity(a, b):
    """Meilleure correlation entre deux autocorrelations d'enveloppe, avec une tolerance de
    +-MAX_SHIFT s sur la position des pics, ponderee par le rapport de leur force de periodicite
    (ecart-type) pour ne pas valider une periodicite quasi inexistante."""
    n = int(round(MAX_SHIFT / LAG_STEP))
    best = np.nan
    for k in range(-n, n + 1):
        c = pearson(a[max(0, k):len(a) + min(0, k)], b[max(0, -k):len(b) + min(0, -k)])
        if not np.isnan(c) and (np.isnan(best) or c > best):
            best = c
    strength = min(np.std(a), np.std(b)) / max(np.std(a), np.std(b))
    return clip01(best) * strength


def motif_similarity(a, b):
    """Ressemblance locale dans le temps : on decoupe l'enveloppe de a en fenetres de WIN s
    contenant du son (pas de HOP s) ; chaque fenetre est cherchee dans b (correlation croisee
    normalisee, toutes les positions). Score = moyenne des meilleures correlations.
    Retourne (score, debut de la meilleure fenetre de a, debut de sa correspondante dans b,
    sa correlation), les debuts etant en echantillons."""
    win, hop = int(WIN * ENV_RATE), int(HOP * ENV_RATE)

    def norm(w):
        w = w - w.mean(axis=1, keepdims=True)
        n = np.linalg.norm(w, axis=1, keepdims=True)
        return np.divide(w, n, out=np.zeros_like(w), where=n > 0)

    cand = list(range(0, len(a) - win + 1, hop))
    energy = np.array([a[k:k + win].mean() for k in cand])
    starts = [k for k, en in zip(cand, energy) if en >= ACTIVE * energy.max()]
    A = norm(np.array([a[k:k + win] for k in starts]))
    B = norm(sliding_window_view(b, win))
    ncc = A @ B.T
    best = ncc.max(axis=1)
    i = int(np.argmax(best))
    return float(best.mean()), starts[i], int(np.argmax(ncc[i])), float(best[i])


def analyse(path):
    x, fs, segments = detect_events(path)
    peaks = [np.max(np.abs(x[int(s * fs):int(e * fs)])) for s, e in segments]
    top = int(np.argmax(peaks))
    s, e = segments[top]

    # Enveloppe du chant entier, de la premiere a la derniere detection, sur une grille commune
    t0 = max(0.0, segments[0][0] - PAD)
    t1 = min(len(x) / fs, segments[-1][1] + PAD)
    env = envelope(x, fs, ms=ENV_MS)
    t = np.arange(t0, t1, 1 / ENV_RATE)
    env = np.interp(t, np.arange(len(x)) / fs, env)

    period, r = estimate_rhythm(x, fs)
    lags = np.arange(RHYTHM_RANGE[0], RHYTHM_RANGE[1], LAG_STEP)
    acf = np.interp(lags * fs, np.arange(len(r)), r)
    acf = acf - np.polyval(np.polyfit(lags, acf, 1), lags)

    return dict(name=path.stem, x=x, fs=fs, segments=segments, n=len(segments), top=top,
                seg=(s, e), spectrum=event_spectrum(x, fs, (s, e)),
                env=env, t0=t0, lags=lags, acf=acf, period=period)


def compare(ref, b):
    spectre = clip01(spectrum_corr(ref["spectrum"][1], b["spectrum"][1]))
    motif, ka, kb, pair = motif_similarity(ref["env"], b["env"])
    motif = clip01(motif)
    rythme = rhythm_similarity(ref["acf"], b["acf"])
    return dict(oiseau=b["name"], duree_chant_s=len(b["env"]) / ENV_RATE, spectre=spectre,
                motif=motif, rythme=rythme, motifs=(motif + rythme) / 2), (ka, kb, pair)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    birds = []
    for p in sorted(SONGS_DIR.glob("*.wav")):
        print(f"Analyse de {p.name} ...")
        birds.append(analyse(p))
    ref = next(b for b in birds if b["name"] == REFERENCE)
    others = [b for b in birds if b is not ref]
    results = {}
    for b in others:
        results[b["name"]] = compare(ref, b)
    rows = sorted((r for r, _ in results.values()), key=lambda r: -(r["spectre"] + r["motifs"]))

    print(f"\nReference : {REFERENCE} - evenement {ref['top'] + 1}/{ref['n']} "
          f"({ref['seg'][0]:.2f}-{ref['seg'][1]:.2f} s) pour le spectre ; "
          f"chant de {len(ref['env']) / ENV_RATE:.1f} s, rythme {ref['period']:.3f} s\n")
    header = (f"{'oiseau':24s}{'chant (s)':>10s}{'SPECTRE':>10s}"
              f"{'motif':>8s}{'rythme':>8s}{'MOTIFS':>9s}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['oiseau']:24s}{r['duree_chant_s']:10.1f}{r['spectre']:10.2f}"
              f"{r['motif']:8.2f}{r['rythme']:8.2f}{r['motifs']:9.2f}")

    with open(OUT_DIR / "w4e_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

    # Scores par chant
    fig, ax = plt.subplots(figsize=(11, 5))
    pos = np.arange(len(rows))
    ax.bar(pos - 0.2, [r["spectre"] for r in rows], 0.4, label="score spectre")
    ax.bar(pos + 0.2, [r["motifs"] for r in rows], 0.4, label="score motifs temporels")
    ax.set_xticks(pos)
    ax.set_xticklabels([r["oiseau"] for r in rows], rotation=40, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (0-1)")
    ax.set_title(f"Comparaison de {REFERENCE} avec les autres chants")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "w4e_scores.png", dpi=150)

    # Evenement retenu pour le spectre de chaque chant
    fig, axes = plt.subplots(len(birds), 1, figsize=(14, 2.1 * len(birds)))
    for ax, b in zip(axes, birds):
        t = np.arange(len(b["x"])) / b["fs"]
        ax.plot(t, b["x"], lw=0.4, color="0.4")
        for k, (s, e) in enumerate(b["segments"]):
            ax.axvspan(s, e, color="red" if k == b["top"] else "orange", alpha=0.5 if k == b["top"] else 0.25)
        ax.set_xlim(0, t[-1])
        ax.set_ylabel(b["name"], rotation=0, ha="right", va="center", fontsize=9)
        ax.set_title(f"{b['n']} evenements - retenu : n{b['top'] + 1} ({b['seg'][0]:.2f}-{b['seg'][1]:.2f} s)",
                     fontsize=8, loc="right", pad=2)
    axes[-1].set_xlabel("Temps (s)")
    fig.suptitle("Evenements detectes (orange) et evenement de plus haute amplitude retenu (rouge)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "w4e_events.png", dpi=150)

    # Comparaisons detaillees : spectres, motifs dans le temps, rythmes
    by_name = {b["name"]: b for b in others}
    for key, title, fname in (("spectrum", "Spectres (dB) des evenements retenus", "w4e_detail_spectre.png"),
                              ("env", "Fenetres de 3 s les mieux appariees (enveloppes)", "w4e_detail_motif.png"),
                              ("acf", "Autocorrelation de l'enveloppe (rythme)", "w4e_detail_rythme.png")):
        fig, axes = plt.subplots(3, 3, figsize=(15, 9))
        for ax, r in zip(axes.ravel(), rows):
            b = by_name[r["oiseau"]]
            if key == "spectrum":
                ax.plot(*ref["spectrum"], lw=0.8, label=REFERENCE)
                ax.plot(*b["spectrum"], lw=0.8, label=b["name"])
                sc = r["spectre"]
                ax.set_xlabel("Frequence (Hz)")
            elif key == "env":
                ka, kb, pair = results[b["name"]][1]
                n = int(WIN * ENV_RATE)
                tt = np.arange(n) / ENV_RATE
                ax.plot(tt, ref["env"][ka:ka + n], label=f"{REFERENCE} ({ref['t0'] + ka / ENV_RATE:.1f} s)")
                ax.plot(tt, b["env"][kb:kb + n], label=f"{b['name']} ({b['t0'] + kb / ENV_RATE:.1f} s)", alpha=0.8)
                sc = r["motif"]
                ax.set_xlabel(f"Temps dans la fenetre (s) - meilleure paire : {pair:.2f}")
            else:
                ax.plot(ref["lags"], ref["acf"], label=REFERENCE)
                ax.plot(b["lags"], b["acf"], label=b["name"])
                sc = r["rythme"]
                ax.set_xlabel("Retard (s)")
            ax.set_title(f"{b['name']} - score {sc:.2f}", fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
        fig.suptitle(f"{title} : {REFERENCE} vs chaque chant")
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, dpi=130)
    plt.show()


if __name__ == "__main__":
    main()
