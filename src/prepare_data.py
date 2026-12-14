"""
prepare_data.py
Lit les enregistrements MIT-BIH, filtre le signal, découpe les battements
autour des pics R annotés, regroupe les classes (AAMI), calcule les intervalles
RR de chaque battement et sauvegarde le tout.
"""
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

RAW_DIR = Path("data/raw/mitdb")
OUT_FILE = Path("data/processed/mitdb_beats.npz")

FS = 360            # fréquence d'échantillonnage de MIT-BIH (Hz)
HALF_WIN = 180      # 180 échantillons avant et après le pic R -> 360 points (~1 s)
LOW, HIGH = 0.5, 40.0
ORDER = 3

# Enregistrements avec stimulateur cardiaque, généralement exclus de l'étude
PACED = {"102", "104", "107", "217"}

# Deux enregistrements issus du même sujet : à vérifier dans la documentation PhysioNet
SAME_SUBJECT = {"202": "201"}

# Regroupement AAMI des annotations
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
CLASSES = ["N", "S", "V", "F", "Q"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def bandpass(sig):
    """Filtre passe-bande 0,5-40 Hz, sans décalage de phase."""
    sos = butter(ORDER, [LOW, HIGH], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, sig)


def compute_rr(r_samples):
    """Intervalles RR (en secondes) pour chaque pic R d'un enregistrement.

    r_samples : positions (en échantillons) des pics R, dans l'ordre.
    Renvoie un tableau (n, 3) : rr_prev, rr_next, rr_ratio.

    - rr_prev  : temps depuis le pic R précédent
    - rr_next  : temps jusqu'au pic R suivant
    - rr_ratio : rr_prev / moyenne des rr_prev de l'enregistrement.
                 < 1 : battement précoce (typique des extrasystoles S et V)
    Le premier battement n'a pas de rr_prev et le dernier n'a pas de rr_next :
    on les remplace par la médiane de l'enregistrement.
    """
    rr = np.diff(r_samples) / FS                  # n-1 intervalles entre pics R
    rr_prev = np.concatenate([[np.nan], rr])      # pas de précédent pour le 1er
    rr_next = np.concatenate([rr, [np.nan]])      # pas de suivant pour le dernier

    rr_prev[0] = np.nanmedian(rr_prev)
    rr_next[-1] = np.nanmedian(rr_next)

    rr_ratio = rr_prev / rr_prev.mean()           # rythme relatif au patient
    return np.stack([rr_prev, rr_next, rr_ratio], axis=1)


def process_record(rec_name):
    """Renvoie les battements (N x 360), leurs labels (N) et leurs RR (N x 3)."""
    record = wfdb.rdrecord(str(RAW_DIR / rec_name))
    ann = wfdb.rdann(str(RAW_DIR / rec_name), "atr")

    # Canal MLII si présent, sinon le premier canal
    ch = record.sig_name.index("MLII") if "MLII" in record.sig_name else 0
    sig = bandpass(record.p_signal[:, ch])

    # Pics R = annotations dont le symbole est un battement (clé de AAMI).
    # Les autres annotations (changement de rythme, bruit...) sont ignorées.
    beats = [(samp, sym) for samp, sym in zip(ann.sample, ann.symbol) if sym in AAMI]
    rr_all = compute_rr(np.array([samp for samp, _ in beats]))

    X, y, rr = [], [], []
    for i, (samp, sym) in enumerate(beats):
        start, end = samp - HALF_WIN, samp + HALF_WIN
        if start < 0 or end > len(sig):
            continue  # battement trop proche du bord (ses RR restent utilisés par ses voisins)

        beat = sig[start:end]
        beat = (beat - beat.mean()) / (beat.std() + 1e-8)  # z-score par battement
        X.append(beat)
        y.append(CLASS_TO_IDX[AAMI[sym]])
        rr.append(rr_all[i])

    return (np.array(X, dtype=np.float32), np.array(y, dtype=np.int64),
            np.array(rr, dtype=np.float32))


def main():
    records = sorted(f.stem for f in RAW_DIR.glob("*.hea"))
    if not records:
        raise SystemExit(f"Aucun fichier .hea trouvé dans {RAW_DIR}")
    records = [r for r in records if r not in PACED]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_X, all_y, all_rr, all_groups, all_records = [], [], [], [], []
    for rec in records:
        X, y, rr = process_record(rec)
        subject = SAME_SUBJECT.get(rec, rec)
        all_X.append(X)
        all_y.append(y)
        all_rr.append(rr)
        all_groups.append(np.array([subject] * len(y)))   # identifiant du SUJET
        all_records.append(np.array([rec] * len(y)))      # identifiant de l'ENREGISTREMENT
        print(f"{rec}: {len(y)} battements")

    X = np.concatenate(all_X)
    y = np.concatenate(all_y)
    rr = np.concatenate(all_rr)
    groups = np.concatenate(all_groups)
    recs = np.concatenate(all_records)

    # groups : sujet (202 et 201 = même personne), utilisé par --split subject
    # records : enregistrement, utilisé par le découpage DS1/DS2 de de Chazal
    np.savez_compressed(OUT_FILE, X=X, y=y, groups=groups, records=recs, rr=rr,
                        classes=np.array(CLASSES))

    print(f"\nTotal : {len(y)} battements sur {len(set(groups))} sujets "
          f"({len(set(recs))} enregistrements)")
    counts = np.bincount(y, minlength=len(CLASSES))
    for c, n in zip(CLASSES, counts):
        print(f"  classe {c} : {n}")
    print(f"RR : valeurs manquantes = {int(np.isnan(rr).sum())}, "
          f"min = {rr.min(axis=0).round(3)}, max = {rr.max(axis=0).round(3)}")
    print(f"Fichier sauvegardé : {OUT_FILE}")


if __name__ == "__main__":
    main()
