import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DIR = Path(__file__).resolve().parent
ROOT_DIR = DIR.parent
LABS_DIR = ROOT_DIR / "lab1-3"
if str(LABS_DIR) not in sys.path:
    sys.path.insert(0, str(LABS_DIR))

from lab2.W3A import read_mono, wav_path
from filtering import LOW_HZ, HIGH_HZ, preprocess_signal

FIG_DIR = Path(__file__).resolve().parent / "Compare_Figures"
FIG_DIR.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# Fichiers par defaut (modifiables ici ou via la ligne de commande)
# ----------------------------------------------------------------------------
REF_WAV_PATH = wav_path
CMP_WAV_PATH = ROOT_DIR / "Bird songs" / "pigeon.wav"

# ----------------------------------------------------------------------------
# Parametres issus de W4A, W4B et W4C
# ----------------------------------------------------------------------------
WIN_MS = 30.0              # W4A : fenetre glissante (ms)
OVERLAP = 0.75             # W4A / W4C : recouvrement
RMS_THRESHOLD = 0.05       # W4A : seuil de detection sur le RMS

F_MIN = 500.0              # W4B : frequence minimale recherchee (Hz)
UPSAMPLE = 8               # W4B : facteur de surechantillonnage des lags
MIN_PEAK = 0.3             # W4B : hauteur minimale d'un pic d'autocorrelation
ENV_MS = 10                # W4B : lissage de l'enveloppe (ms)
RHYTHM_RANGE = (0.2, 1.5)  # W4B : plage de periode rythmique (s)
PITCH_WIN_MS = 40.0        # Sous-fenetre pour suivre l'evolution de f0 (ms)

NPERSEG = 1024             # W4C : taille de fenetre STFT
N_FFT = 1024               # W4C : taille FFT
EPS = 1e-12


# ----------------------------------------------------------------------------
# 1. FONCTIONS REPRISES DE W4A, W4B ET W4C
# ----------------------------------------------------------------------------
def sliding_frames(x, fs, win_ms=WIN_MS, overlap=OVERLAP):
    """Decoupe le signal en fenetres glissantes (logique W4A)."""
    nperseg = max(1, int(round(fs * win_ms / 1000.0)))
    hop = max(1, int(round(nperseg * (1.0 - overlap))))
    frames = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::hop]
    times = (np.arange(frames.shape[0]) * hop + nperseg / 2.0) / fs
    return frames, times


def detect_segments_rms(x, fs, threshold=RMS_THRESHOLD):
    """Detecte les segments actifs via le RMS (logique W4A)."""
    frames, times = sliding_frames(x, fs)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = rms >= threshold
    segments = []
    start = None
    for t, is_act in zip(times, active):
        if is_act and start is None:
            start = t
        elif not is_act and start is not None:
            segments.append((start, t))
            start = None
    if start is not None:
        segments.append((start, times[-1]))
    return segments, times, rms


def autocorrelation(x, remove_mean=True, upsample=1):
    """Calcule l'autocorrelation normalisee via FFT (logique W4B)."""
    x = np.asarray(x, dtype=np.float64)
    if remove_mean:
        x = x - np.mean(x)
    n = len(x)
    if n < 2:
        return np.array([1.0])
    n_fft = 1 << (2 * n - 1).bit_length()
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    r = np.fft.irfft(power, n=n_fft * upsample)[: n * upsample]
    return r / r[0] if r[0] > 0 else r


def first_peak(r, start, stop, min_height=MIN_PEAK):
    """Trouve le premier pic significatif (logique W4B)."""
    for i in range(max(start, 1), min(stop, len(r) - 1)):
        if r[i] > min_height and r[i] > r[i - 1] and r[i] >= r[i + 1]:
            return i
    return None


def parabolic_interpolation(r, i):
    """Affine la position du pic par interpolation parabolique (logique W4B)."""
    denom = r[i - 1] - 2 * r[i] + r[i + 1]
    return i if denom == 0 else i + 0.5 * (r[i - 1] - r[i + 1]) / denom


def estimate_f0(segment, fs):
    """Estime la frequence fondamentale f0 d'un segment actif (logique W4B)."""
    fs_eff = fs * UPSAMPLE
    r = autocorrelation(segment, upsample=UPSAMPLE)
    below = np.where(r < 0)[0]
    if len(below) == 0:
        return None
    i = first_peak(r, below[0], int(fs_eff / F_MIN))
    if i is None:
        return None
    lag = parabolic_interpolation(r, i)
    return fs_eff / lag


def track_f0_values(x, fs, segments):
    """Estime f0 sur des sous-fenetres de 40 ms dans les zones actives."""
    f0_values = []
    win_len = max(1, int(round(fs * PITCH_WIN_MS / 1000.0)))
    hop = max(1, win_len // 2)

    for s, e in segments:
        seg = x[int(s * fs): int(e * fs)]
        if len(seg) < win_len:
            f0 = estimate_f0(seg, fs)
            if f0 is not None:
                f0_values.append(f0)
        else:
            for start_idx in range(0, len(seg) - win_len + 1, hop):
                sub = seg[start_idx: start_idx + win_len]
                f0 = estimate_f0(sub, fs)
                if f0 is not None:
                    f0_values.append(f0)
    return np.asarray(f0_values, dtype=np.float64)


def estimate_rhythm(x, fs):
    """Estime la periode de repetition des notes sur l'enveloppe (logique W4B)."""
    k = max(1, int(fs * ENV_MS / 1000))
    env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
    r = autocorrelation(env, remove_mean=True, upsample=1)
    i = first_peak(r, int(RHYTHM_RANGE[0] * fs), int(RHYTHM_RANGE[1] * fs))
    period = None if i is None else parabolic_interpolation(r, i) / fs
    return period, r


def analyze_spectrum_active(x, fs, segments):
    """Calcule le spectre moyen (dB) et l'etalement spectral sur les zones actives (W4C)."""
    nperseg = min(NPERSEG, len(x))
    hop = max(1, int(round(nperseg * (1 - OVERLAP))))
    frames = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::hop]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nperseg) / nperseg)  # Hann
    spec = np.abs(np.fft.rfft(frames * win, n=N_FFT, axis=1)) / np.sum(win)
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / fs)
    times = (np.arange(len(frames)) * hop + nperseg / 2.0) / fs

    mask = np.zeros(len(times), dtype=bool)
    for s, e in segments:
        mask |= (times >= s) & (times <= e)
    if not np.any(mask):
        mask[:] = True

    mean_amp = np.mean(spec[mask], axis=0)
    mean_db = 20 * np.log10(mean_amp + EPS)

    # Variance spectrale (etalement autour du centroide spectral, en Hz^2)
    valid = (freqs >= max(F_MIN, LOW_HZ)) & (freqs <= HIGH_HZ)
    power_band = (mean_amp[valid]) ** 2
    freqs_band = freqs[valid]
    total_power = np.sum(power_band)
    if total_power > 0:
        weights = power_band / total_power
        centroid = float(np.sum(freqs_band * weights))
        spec_var = float(np.sum(((freqs_band - centroid) ** 2) * weights))
        spec_std = float(np.sqrt(spec_var))
    else:
        centroid, spec_var, spec_std = 0.0, 0.0, 0.0

    return freqs, mean_db, centroid, spec_var, spec_std


# ----------------------------------------------------------------------------
# 2. EXTRACTION DE PROFIL ET CALCUL DE CORRESPONDANCE
# ----------------------------------------------------------------------------
def resample_if_needed(x, fs, target_fs):
    """Reechantillonne x vers target_fs si les deux WAV ont des fs differents."""
    if fs == target_fs:
        return x, fs
    duration = len(x) / fs
    new_len = int(round(duration * target_fs))
    old_t = np.linspace(0, duration, len(x), endpoint=False)
    new_t = np.linspace(0, duration, new_len, endpoint=False)
    return np.interp(new_t, old_t, x), target_fs


def extract_audio_profile(path, target_fs=None):
    """Extrait l'ensemble des descripteurs W4A / W4B / W4C d'un fichier WAV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier audio introuvable : {path}")

    x, fs, _, _ = read_mono(path)
    x = preprocess_signal(x, fs)
    if target_fs is not None:
        x, fs = resample_if_needed(x, fs, target_fs)

    # W4A : segments actifs et statistiques de duree
    segments, times, rms = detect_segments_rms(x, fs)
    if not segments:
        raise ValueError(f"Aucun evenement detecte apres filtrage : {path}")
    durations = [e - s for s, e in segments]
    mean_dur = float(np.mean(durations)) if durations else 0.0

    # W4B : suivi de f0, moyenne, mediane et variance / ecart-type des frequences
    f0_values = track_f0_values(x, fs, segments)
    if len(f0_values) > 0:
        mean_f0 = float(np.mean(f0_values))
        median_f0 = float(np.median(f0_values))
        f0_var = float(np.var(f0_values))
        f0_std = float(np.std(f0_values))
    else:
        mean_f0, median_f0, f0_var, f0_std = None, None, None, None

    # W4B : rythme global sur la zone active
    if segments:
        active_zone = x[int(segments[0][0] * fs): int(segments[-1][1] * fs)]
    else:
        active_zone = x
    rhythm_period, env_corr = estimate_rhythm(active_zone, fs)

    # W4C : spectre moyen et variance spectrale
    freqs, spec_db, centroid, spec_var, spec_std = analyze_spectrum_active(x, fs, segments)

    return {
        "name": path.name,
        "x": x,
        "fs": fs,
        "times": times,
        "rms": rms,
        "segments": segments,
        "mean_dur": mean_dur,
        "f0_values": f0_values,
        "mean_f0": mean_f0,
        "f0": median_f0,
        "f0_var": f0_var,
        "f0_std": f0_std,
        "rhythm_period": rhythm_period,
        "env_corr": env_corr,
        "freqs": freqs,
        "spec_db": spec_db,
        "centroid": centroid,
        "spec_var": spec_var,
        "spec_std": spec_std,
    }


def compute_similarity(ref, cmp):
    """Calcule les scores de correspondance (0 a 100 %) entre ref et cmp."""
    scores = {}

    # 1. Correspondance spectrale (W4C)
    band = (ref["freqs"] >= LOW_HZ) & (ref["freqs"] <= HIGH_HZ)
    s1 = ref["spec_db"][band] - np.mean(ref["spec_db"][band])
    s2 = cmp["spec_db"][band] - np.mean(cmp["spec_db"][band])
    denom = np.linalg.norm(s1) * np.linalg.norm(s2)
    corr_spec = float(np.dot(s1, s2) / denom) if denom > 0 else 0.0
    scores["Spectre (W4C)"] = max(0.0, corr_spec) * 100.0

    # 2. Correspondance de hauteur tonale f0 (W4B)
    if ref["f0"] is not None and cmp["f0"] is not None:
        rel_err_f0 = abs(ref["f0"] - cmp["f0"]) / max(ref["f0"], cmp["f0"])
        scores["Hauteur f0 (W4B)"] = max(0.0, 1.0 - rel_err_f0) * 100.0
    else:
        scores["Hauteur f0 (W4B)"] = 0.0

    # 3. Correspondance de variance / modulation des frequences (W4B + W4C)
    if ref["f0_std"] is not None and cmp["f0_std"] is not None:
        scale_f0 = max(ref["f0_std"], cmp["f0_std"], 50.0)
        sim_f0_var = max(0.0, 1.0 - abs(ref["f0_std"] - cmp["f0_std"]) / scale_f0)
    else:
        sim_f0_var = 0.0

    scale_spec = max(ref["spec_std"], cmp["spec_std"], 1.0)
    sim_spec_var = max(0.0, 1.0 - abs(ref["spec_std"] - cmp["spec_std"]) / scale_spec)
    scores["Variance freq."] = (0.6 * sim_f0_var + 0.4 * sim_spec_var) * 100.0

    # 4. Correspondance de rythme (W4B)
    if ref["rhythm_period"] is not None and cmp["rhythm_period"] is not None:
        rel_err_r = abs(ref["rhythm_period"] - cmp["rhythm_period"]) / max(
            ref["rhythm_period"], cmp["rhythm_period"]
        )
        scores["Rythme (W4B)"] = max(0.0, 1.0 - rel_err_r) * 100.0
    else:
        scores["Rythme (W4B)"] = (
            50.0 if (ref["rhythm_period"] is None and cmp["rhythm_period"] is None) else 0.0
        )

    # 5. Correspondance temporelle : duree moyenne des notes (W4A)
    if ref["mean_dur"] > 0 and cmp["mean_dur"] > 0:
        rel_err_d = abs(ref["mean_dur"] - cmp["mean_dur"]) / max(ref["mean_dur"], cmp["mean_dur"])
        scores["Duree notes (W4A)"] = max(0.0, 1.0 - rel_err_d) * 100.0
    else:
        scores["Duree notes (W4A)"] = 0.0

    global_score = (
        0.20 * scores["Spectre (W4C)"]
        + 0.25 * scores["Hauteur f0 (W4B)"]
        + 0.25 * scores["Variance freq."]
        + 0.15 * scores["Rythme (W4B)"]
        + 0.15 * scores["Duree notes (W4A)"]
    )
    return global_score, scores


def gaussian_curve(freqs, mean, std):
    """Calcule une courbe gaussienne normalisee (sommet = 1) de moyenne mean et ecart-type std."""
    sigma = max(float(std), 15.0)  # Largeur minimale de 15 Hz pour rester lisible sur le graphe
    return np.exp(-0.5 * ((freqs - mean) / sigma) ** 2)


def plot_comparison(ref, cmp, global_score, scores):
    """Genere un graphique comparatif W4A + W4B + W4C avec les gaussiennes de variance."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 11))

    # 1. Enveloppe RMS et segments detectes (W4A)
    axes[0].plot(ref["times"], ref["rms"], label=f"Ref: {ref['name']} ({len(ref['segments'])} seg.)")
    axes[0].plot(cmp["times"], cmp["rms"], alpha=0.8, label=f"Cmp: {cmp['name']} ({len(cmp['segments'])} seg.)")
    axes[0].axhline(RMS_THRESHOLD, color="red", linestyle="--", linewidth=0.8, label="Seuil RMS")
    axes[0].set_ylabel("RMS")
    axes[0].set_xlabel("Temps (s)")
    axes[0].set_title("1. Detection temporelle RMS (W4A)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 2. Autocorrélation de l'enveloppe pour le rythme (W4B)
    lags_ref = np.arange(len(ref["env_corr"])) / ref["fs"]
    lags_cmp = np.arange(len(cmp["env_corr"])) / cmp["fs"]
    axes[1].plot(
        lags_ref[lags_ref <= 2.0],
        ref["env_corr"][lags_ref <= 2.0],
        label=f"Ref (T={ref['rhythm_period'] or 0:.3f} s)",
    )
    axes[1].plot(
        lags_cmp[lags_cmp <= 2.0],
        cmp["env_corr"][lags_cmp <= 2.0],
        alpha=0.8,
        label=f"Cmp (T={cmp['rhythm_period'] or 0:.3f} s)",
    )
    axes[1].set_ylabel("Autocorrelation")
    axes[1].set_xlabel("Lag (s)")
    axes[1].set_title("2. Autocorrelation de l'enveloppe / Rythme (W4B)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # 3. Profil spectral moyen des zones actives (W4C)
    axes[2].plot(ref["freqs"], ref["spec_db"], label=f"Ref (f0={ref['f0'] or 0:.0f} Hz)")
    axes[2].plot(cmp["freqs"], cmp["spec_db"], alpha=0.8, label=f"Cmp (f0={cmp['f0'] or 0:.0f} Hz)")
    axes[2].set_xlim(0, min(8000, ref["fs"] / 2))
    axes[2].set_ylabel("Amplitude (dB)")
    axes[2].set_xlabel("Frequence (Hz)")
    axes[2].set_title("3. Profil spectral moyen sur segments actifs (W4C)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    # 4. Courbes gaussiennes de dispersion / variance des frequences
    f_max = min(8000, ref["fs"] / 2)
    f_grid = np.linspace(0, f_max, 1200)

    # Gaussiennes du spectre (centroide spectral + variance spectrale)
    g_spec_ref = gaussian_curve(f_grid, ref["centroid"], ref["spec_std"])
    g_spec_cmp = gaussian_curve(f_grid, cmp["centroid"], cmp["spec_std"])
    axes[3].plot(
        f_grid, g_spec_ref, color="tab:blue", linewidth=1.8,
        label=f"Ref Spectre (mu={ref['centroid']:.0f} Hz, Var={ref['spec_var']:.0f} Hz^2)",
    )
    axes[3].fill_between(f_grid, g_spec_ref, color="tab:blue", alpha=0.15)
    axes[3].plot(
        f_grid, g_spec_cmp, color="tab:orange", linewidth=1.8,
        label=f"Cmp Spectre (mu={cmp['centroid']:.0f} Hz, Var={cmp['spec_var']:.0f} Hz^2)",
    )
    axes[3].fill_between(f_grid, g_spec_cmp, color="tab:orange", alpha=0.15)

    # Gaussiennes de la fondamentale f0 (moyenne f0 + variance de f0)
    if ref["mean_f0"] is not None and ref["f0_std"] is not None:
        g_f0_ref = gaussian_curve(f_grid, ref["mean_f0"], ref["f0_std"])
        axes[3].plot(
            f_grid, g_f0_ref, color="tab:blue", linestyle="--", linewidth=1.3,
            label=f"Ref f0 (mu={ref['mean_f0']:.0f} Hz, Var={ref['f0_var']:.0f} Hz^2)",
        )
    if cmp["mean_f0"] is not None and cmp["f0_std"] is not None:
        g_f0_cmp = gaussian_curve(f_grid, cmp["mean_f0"], cmp["f0_std"])
        axes[3].plot(
            f_grid, g_f0_cmp, color="tab:orange", linestyle="--", linewidth=1.3,
            label=f"Cmp f0 (mu={cmp['mean_f0']:.0f} Hz, Var={cmp['f0_var']:.0f} Hz^2)",
        )

    axes[3].set_xlim(0, f_max)
    axes[3].set_ylim(0, 1.1)
    axes[3].set_ylabel("Densite norm.")
    axes[3].set_xlabel("Frequence (Hz)")
    axes[3].set_title("4. Gaussiennes des variances frequentielles (Spectre en plein, f0 en pointilles)")
    axes[3].legend(fontsize=8, loc="upper right")
    axes[3].grid(alpha=0.3)

    fig.suptitle(
        f"Correspondance globale : {global_score:.1f} % ({ref['name']} vs {cmp['name']})",
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = FIG_DIR / "comparison_result.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nGraphique sauvegarde dans : {out_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare deux fichiers WAV d'oiseaux.")
    parser.add_argument(
        "--ref", "-r", type=Path, default=REF_WAV_PATH, help="Fichier WAV de reference"
    )
    parser.add_argument(
        "--cmp", "-c", type=Path, default=CMP_WAV_PATH, help="Fichier WAV a comparer"
    )
    parser.add_argument(
        "positional_cmp",
        nargs="?",
        type=Path,
        default=None,
        help="Optionnel : second fichier WAV a comparer",
    )
    args = parser.parse_args()

    cmp_file = args.positional_cmp if args.positional_cmp is not None else args.cmp

    ref_profile = extract_audio_profile(args.ref)
    cmp_profile = extract_audio_profile(cmp_file, target_fs=ref_profile["fs"])

    global_score, details = compute_similarity(ref_profile, cmp_profile)

    print(f"=== COMPARAISON : {ref_profile['name']} vs {cmp_profile['name']} ===")
    for critere, val in details.items():
        print(f"  - {critere:20s} : {val:5.1f} %")

    print("\n--- Details des variances frequentielles ---")
    print(
        f"  Ref ({ref_profile['name']}) : Var(f0) = {ref_profile['f0_var'] or 0:.1f} Hz^2 "
        f"(std = {ref_profile['f0_std'] or 0:.1f} Hz) | Var(spectre) = {ref_profile['spec_var']:.1f} Hz^2 "
        f"(std = {ref_profile['spec_std']:.1f} Hz)"
    )
    print(
        f"  Cmp ({cmp_profile['name']}) : Var(f0) = {cmp_profile['f0_var'] or 0:.1f} Hz^2 "
        f"(std = {cmp_profile['f0_std'] or 0:.1f} Hz) | Var(spectre) = {cmp_profile['spec_var']:.1f} Hz^2 "
        f"(std = {cmp_profile['spec_std']:.1f} Hz)"
    )
    print(f"\n>>> CORRESPONDANCE GLOBALE : {global_score:.1f} %")

    plot_comparison(ref_profile, cmp_profile, global_score, details)