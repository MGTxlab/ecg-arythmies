"""
dataset.py — Chargement des battements MIT-BIH, découpage train / val / test,
plafonnement et standardisation des intervalles RR.

Deux découpages possibles :
  --split ds      (défaut) : découpage inter-patients de de Chazal et al. (2004).
                   Test = DS2 en entier. Validation choisie dans DS1 par une
                   RÈGLE déterministe (pas de tirage aléatoire, pas de graine).
  --split subject : découpage aléatoire par sujet (ancienne version).

Dans tous les cas on sépare des ENREGISTREMENTS ou des SUJETS, jamais des
battements : un modèle ne doit jamais être testé sur un patient déjà vu.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Chemins : tout est relatif au dossier racine ecg-arythmies
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "mitdb_beats.npz"
SPLIT_PATH = ROOT / "reports" / "split.json"

# Classes conservées (index d'origine dans le .npz). Q (index 4) est exclue.
KEPT_CLASSES = [0, 1, 2, 3]  # N, S, V, F

# Découpage de de Chazal et al. (2004) : 22 enregistrements chacun.
# Les 4 enregistrements avec stimulateur (102, 104, 107, 217) n'y figurent pas.
# Limite connue : 201 (DS1) et 202 (DS2) proviennent du même sujet.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

# Paramètres de la règle de validation (DS1 uniquement)
VAL_MAX_TOTAL = 0.25      # (a) validation <= 25 % des battements de DS1
VAL_MAX_PER_CLASS = 0.30  # (b) validation <= 30 % des battements de chaque classe
TRAIN_MIN_PER_CLASS = 0.70  # contrôle : le train garde >= 70 % de chaque classe

# Plafonds des RR : au-delà, ce sont des artefacts (ex. épisodes de flutter
# de l'enregistrement 207, sans battement annoté, qui donnent des RR de 100 s)
RR_MAX_SECONDS = 3.0      # rr_prev et rr_next
RR_RATIO_RANGE = (0.0, 3.0)
RR_NAMES = ["rr_prev", "rr_next", "rr_ratio"]

# Colonne du .npz qui identifie l'unité de découpage selon le mode choisi
SPLIT_KEY = {"ds": "records", "subject": "groups"}
UNIT_NAME = {"ds": "enregistrements", "subject": "sujets"}


# ---------------------------------------------------------------------------
# 1) Chargement et filtrage des données
# ---------------------------------------------------------------------------
def load_data(npz_path=DATA_PATH):
    """Charge le .npz, retire la classe Q et renumérote les labels de 0 à 3.

    Renvoie un dictionnaire : X (N, 360), rr (N, 3) BRUTS, y (N,),
    groups (sujet), records (enregistrement), class_names.
    """
    data = np.load(npz_path)
    if "rr" not in data.files or "records" not in data.files:
        raise SystemExit("Le .npz ne contient pas 'rr' / 'records' : "
                         "relancez d'abord python src/prepare_data.py")

    y = data["y"].astype(np.int64)
    mask = np.isin(y, KEPT_CLASSES)      # on garde uniquement N, S, V, F

    # Renumérotation ancien index -> nouvel index (ici l'identité 0..3)
    remap = {old: new for new, old in enumerate(KEPT_CLASSES)}
    all_classes = [str(c) for c in data["classes"]]

    return {
        "X": data["X"][mask].astype(np.float32),
        "rr": data["rr"][mask].astype(np.float32),
        "y": np.array([remap[v] for v in y[mask]], dtype=np.int64),
        "groups": data["groups"][mask].astype(str),
        "records": data["records"][mask].astype(str),
        "class_names": [all_classes[i] for i in KEPT_CLASSES],
    }


# ---------------------------------------------------------------------------
# 2) Intervalles RR : plafonnement puis standardisation
# ---------------------------------------------------------------------------
def clip_rr(rr):
    """Plafonne rr_prev et rr_next à 3 s, et rr_ratio dans [0, 3]."""
    rr = rr.copy()
    rr[:, 0] = np.minimum(rr[:, 0], RR_MAX_SECONDS)
    rr[:, 1] = np.minimum(rr[:, 1], RR_MAX_SECONDS)
    rr[:, 2] = np.clip(rr[:, 2], *RR_RATIO_RANGE)
    return rr


def fit_rr_stats(rr_train):
    """Moyenne et écart-type de chaque colonne, calculés sur le TRAIN seulement
    (après plafonnement). La validation et le test n'y contribuent pas : sinon
    une information sur ces données fuiterait dans le prétraitement."""
    rr = clip_rr(rr_train)
    return {"mean": rr.mean(axis=0).tolist(), "std": rr.std(axis=0).tolist()}


def transform_rr(rr, stats):
    """Plafonne puis standardise : (valeur - moyenne_train) / écart-type_train.
    Les 3 colonnes ont alors la même échelle (~0 ± 1) que les sorties du CNN."""
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    return ((clip_rr(rr) - mean) / std).astype(np.float32)


# ---------------------------------------------------------------------------
# 3) Dataset PyTorch
# ---------------------------------------------------------------------------
class ECGBeatsDataset(Dataset):
    """Chaque élément : (signal (1, 360), intervalles RR standardisés (3,), label)."""

    def __init__(self, X, rr, y):
        self.X = torch.from_numpy(X).float()
        self.rr = torch.from_numpy(rr).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        # unsqueeze(0) ajoute la dimension « canal » : (360,) -> (1, 360)
        return self.X[i].unsqueeze(0), self.rr[i], self.y[i]


# ---------------------------------------------------------------------------
# 4) Découpages
# ---------------------------------------------------------------------------
def _has_all_classes(y, units, chosen, n_classes):
    """Vrai si les battements des unités `chosen` couvrent toutes les classes."""
    return len(np.unique(y[np.isin(units, chosen)])) == n_classes


def split_by_subject(groups, test_fraction, seed, y=None, max_tries=1000):
    """Découpage ALÉATOIRE par unité (utilisé seulement avec --split subject).

    Renvoie (unités_partie_1, unités_partie_2), deux tableaux triés et disjoints.
    Si y est fourni, on retire au sort jusqu'à ce que chaque classe soit
    présente des deux côtés.
    """
    rng = np.random.default_rng(seed)
    units = np.unique(groups)
    n_second = max(1, int(round(len(units) * test_fraction)))
    n_classes = None if y is None else len(np.unique(y))

    for _ in range(max_tries):
        perm = rng.permutation(units)
        second, first = np.sort(perm[:n_second]), np.sort(perm[n_second:])
        if y is None or (_has_all_classes(y, groups, first, n_classes)
                         and _has_all_classes(y, groups, second, n_classes)):
            break
    else:
        raise RuntimeError("Impossible de trouver un découpage couvrant toutes les classes.")

    assert set(first).isdisjoint(second), "Fuite : unité présente des deux côtés !"
    return first, second


def counts_per_record(records, y, record_list, n_classes):
    """Nombre de battements par classe pour chaque enregistrement de la liste."""
    return {r: np.bincount(y[records == r], minlength=n_classes) for r in record_list}


def select_validation_ds1(records, y, n_classes):
    """Règle DÉTERMINISTE de choix de la validation, appliquée à DS1 seulement.

    1. On compte les battements par classe de chaque enregistrement de DS1.
    2. On trie par nombre DÉCROISSANT de battements S + F : on essaie d'abord
       les enregistrements riches en classes rares, pour que la validation
       puisse mesurer S et F (sinon le F1 macro de validation n'aurait pas de sens).
    3. On ajoute un enregistrement à la validation seulement si :
         (a) total validation <= 25 % du total de DS1,
         (b) pour chaque classe, validation <= 30 % des battements de DS1.
       Sinon on passe au suivant. (208, qui porte 372 F sur 414, est donc
       refusé par la règle (b) et reste dans le train.)
    4. Le reste de DS1 forme le train.

    DS2 n'intervient à aucun moment dans ce choix.
    """
    ds1 = [str(r) for r in DS1]
    counts = counts_per_record(records, y, ds1, n_classes)
    ds1_total = sum(counts.values())                   # effectifs par classe de DS1

    # Tri décroissant sur S + F ; à égalité, ordre du numéro (déterministe)
    order = sorted(ds1, key=lambda r: (-(counts[r][1] + counts[r][3]), r))

    val, val_counts = [], np.zeros(n_classes, dtype=np.int64)
    for r in order:
        candidate = val_counts + counts[r]
        ok_total = candidate.sum() <= VAL_MAX_TOTAL * ds1_total.sum()       # règle (a)
        ok_class = np.all(candidate <= VAL_MAX_PER_CLASS * ds1_total)       # règle (b)
        if ok_total and ok_class:
            val.append(r)
            val_counts = candidate

    train = [r for r in ds1 if r not in val]
    return sorted(train), sorted(val), counts, ds1_total


def check_train_share(counts, train, ds1_total, class_names):
    """Contrôle : chaque classe garde au moins 70 % de ses battements DS1 en train."""
    train_total = sum(counts[r] for r in train)
    share = train_total / ds1_total
    print("Part de chaque classe de DS1 conservée en train :")
    for c, s, n, t in zip(class_names, share, train_total, ds1_total):
        flag = "OK" if s >= TRAIN_MIN_PER_CLASS else "ÉCHEC"
        print(f"  {c} : {n:>6} / {t:<6} = {s:6.1%}  [{flag}]")
    print()
    assert np.all(share >= TRAIN_MIN_PER_CLASS), \
        f"Une classe garde moins de {TRAIN_MIN_PER_CLASS:.0%} de ses battements en train"


def print_record_table(title, recs, counts, class_names):
    """Affiche les effectifs par classe de chaque enregistrement d'une partie."""
    print(f"{title} ({len(recs)} enregistrements)")
    print("  enreg. " + " ".join(f"{c:>6}" for c in class_names) + "   total")
    for r in recs:
        c = counts[r]
        print(f"  {r:<6} " + " ".join(f"{v:>6}" for v in c) + f"  {c.sum():>6}")
    tot = sum(counts[r] for r in recs)
    print("  TOTAL  " + " ".join(f"{v:>6}" for v in tot) + f"  {tot.sum():>6}\n")


def compute_split(data, split="ds", val_fraction=0.2, test_fraction=0.2, seed=42,
                  verbose=True):
    """Calcule les listes d'unités (enregistrements ou sujets) de chaque partie."""
    y, n_classes = data["y"], len(data["class_names"])

    if split == "ds":
        missing = sorted(set(str(r) for r in DS1 + DS2) - set(data["records"]))
        if missing:
            raise SystemExit(f"Enregistrements DS absents du .npz : {missing}")
        train, val, counts, ds1_total = select_validation_ds1(data["records"], y, n_classes)
        test = sorted(str(r) for r in DS2)              # test = DS2, en entier
        if verbose:
            print_record_table("TRAIN (DS1)", train, counts, data["class_names"])
            print_record_table("VALIDATION (DS1)", val, counts, data["class_names"])
            check_train_share(counts, train, ds1_total, data["class_names"])
        rule = (f"DS1 trié par S+F décroissant ; ajout en validation si total <= "
                f"{VAL_MAX_TOTAL:.0%} de DS1 et chaque classe <= {VAL_MAX_PER_CLASS:.0%}")
    elif split == "subject":
        groups = data["groups"]
        trainval, test = split_by_subject(groups, test_fraction, seed, y=y)
        m_tv = np.isin(groups, trainval)
        train, val = split_by_subject(groups[m_tv], val_fraction, seed, y=y[m_tv])
        rule = f"aléatoire par sujet (graine {seed})"
    else:
        raise ValueError(f"split inconnu : {split}")

    return {"split": split, "rule": rule,
            "train": [str(u) for u in train],
            "val": [str(u) for u in val],
            "test": [str(u) for u in test]}


# ---------------------------------------------------------------------------
# 5) DataLoaders à partir des listes d'unités et des statistiques RR
# ---------------------------------------------------------------------------
def part_masks(data, split_lists):
    """Masques battement par battement de chaque partie, avec garde-fous."""
    units = data[SPLIT_KEY[split_lists["split"]]]
    parts = {p: split_lists[p] for p in ("train", "val", "test")}
    assert set(parts["train"]).isdisjoint(parts["val"]), "train/val se recouvrent"
    assert set(parts["train"]).isdisjoint(parts["test"]), "train/test se recouvrent"
    assert set(parts["val"]).isdisjoint(parts["test"]), "val/test se recouvrent"
    for p, lst in parts.items():
        unknown = set(lst) - set(units)
        assert not unknown, f"{p} : unités inconnues {sorted(unknown)}"
    return {p: np.isin(units, lst) for p, lst in parts.items()}


def build_loaders(data, split_lists, rr_stats, batch_size=128, verbose=True):
    """Construit les DataLoaders à partir de listes et de statistiques RR fixées.

    Utilisé par train.py (valeurs fraîchement calculées) et evaluate.py
    (valeurs relues dans split.json, sans aucun recalcul).
    """
    masks = part_masks(data, split_lists)
    n_classes = len(data["class_names"])

    pin = torch.cuda.is_available()   # accélère le transfert CPU -> GPU
    loaders, rr_check = {}, {}
    for p, m in masks.items():
        rr = transform_rr(data["rr"][m], rr_stats)
        rr_check[p] = (rr.mean(axis=0), rr.std(axis=0))
        ds = ECGBeatsDataset(data["X"][m], rr, data["y"][m])
        # num_workers=0 : le plus simple sous Windows (données en mémoire)
        loaders[p] = DataLoader(ds, batch_size=batch_size, shuffle=(p == "train"),
                                pin_memory=pin)

    info = {
        **split_lists,
        "class_names": data["class_names"],
        "y_train": data["y"][masks["train"]],
        "n_beats": {p: int(m.sum()) for p, m in masks.items()},
        "class_counts": {p: np.bincount(data["y"][m], minlength=n_classes).tolist()
                         for p, m in masks.items()},
    }
    if verbose:
        print_split_summary(data, split_lists["split"], masks)
        print("RR après plafonnement + standardisation (moyenne / écart-type) :")
        for p, (mu, sd) in rr_check.items():
            print(f"  {p:<5} " + "  ".join(
                f"{n}={a:+.3f}/{b:.3f}" for n, a, b in zip(RR_NAMES, mu, sd)))
        print("  (attendu : moyenne ~0 et écart-type ~1 sur le train)\n")
    return loaders["train"], loaders["val"], loaders["test"], info


def save_split(split_lists, rr_stats, info, path=SPLIT_PATH):
    """Écrit reports/split.json : listes, statistiques RR et effectifs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        **split_lists,
        "rr_stats": {**rr_stats, "columns": RR_NAMES,
                     "clip": {"rr_prev_max": RR_MAX_SECONDS, "rr_next_max": RR_MAX_SECONDS,
                              "rr_ratio_range": list(RR_RATIO_RANGE)}},
        "class_names": info["class_names"],
        "n_beats": info["n_beats"],
        "class_counts": info["class_counts"],
    }
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split(path=SPLIT_PATH):
    """Relit reports/split.json (aucun recalcul du découpage)."""
    return json.loads(path.read_text(encoding="utf-8"))


def make_loaders(split="ds", batch_size=128, val_fraction=0.2, test_fraction=0.2,
                 seed=42, npz_path=DATA_PATH, verbose=True):
    """Utilisé par train.py : charge les données, calcule le découpage et les
    statistiques RR (sur le train), sauvegarde split.json, renvoie
    (train_loader, val_loader, test_loader, info)."""
    data = load_data(npz_path)
    split_lists = compute_split(data, split, val_fraction, test_fraction, seed, verbose)
    m_train = part_masks(data, split_lists)["train"]
    rr_stats = fit_rr_stats(data["rr"][m_train])        # train UNIQUEMENT
    loaders = build_loaders(data, split_lists, rr_stats, batch_size, verbose)
    save_split(split_lists, rr_stats, loaders[3])
    return loaders


def print_split_summary(data, split, masks):
    """Nombre d'unités, de battements et répartition des classes par partie."""
    names = data["class_names"]
    units = data[SPLIT_KEY[split]]
    unit_name = UNIT_NAME[split]
    header = (f"{'partie':<6} {unit_name:>15} {'battements':>10}  "
              + "  ".join(f"{c:>6}" for c in names))
    print(header)
    print("-" * len(header))
    for p, m in masks.items():
        counts = np.bincount(data["y"][m], minlength=len(names))
        print(f"{p:<6} {len(np.unique(units[m])):>15} {int(m.sum()):>10}  "
              + "  ".join(f"{c:>6}" for c in counts))
    print()
