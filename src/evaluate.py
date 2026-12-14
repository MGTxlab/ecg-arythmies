"""
evaluate.py — Évaluation UNIQUE du modèle retenu sur le jeu de test (DS2).

Tout est relu, rien n'est recalculé :
  - reports/split.json   : listes train / val / test + statistiques RR du train
  - reports/best_model.pt : poids du modèle choisi sur la validation

Usage (depuis le dossier ecg-arythmies) :
    python src/evaluate.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # génère les PNG sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from dataset import DS2, SPLIT_PATH, UNIT_NAME, build_loaders, load_data, load_split
from model import ECGCNN

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL_PATH = REPORTS / "best_model.pt"
LOG_PATH = REPORTS / "metrics_log.csv"
REPORT_PATH = REPORTS / "classification_report.txt"


# ---------------------------------------------------------------------------
# Prédictions sur le jeu de test
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    for xb, rrb, yb in loader:
        preds.append(model(xb.to(device), rrb.to(device)).argmax(1).cpu())
        trues.append(yb)
    return torch.cat(trues).numpy(), torch.cat(preds).numpy()


# ---------------------------------------------------------------------------
# Figure 1 : matrice de confusion
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, class_names, path):
    """Chaque case : nombre de battements et, entre parenthèses, pourcentage de
    la ligne. La diagonale donne donc directement le RAPPEL de chaque classe."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)  # couleur = % de la ligne
    fig.colorbar(im, ax=ax, label="Proportion de la classe réelle")

    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion - jeu de test")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.1%})",
                    ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 : courbes d'apprentissage à partir du CSV
# ---------------------------------------------------------------------------
def plot_training_curves(log_path, best_epoch, path):
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]
    val_f1 = [float(r["val_f1_macro"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, train_loss, "o-", label="train")
    ax1.plot(epochs, val_loss, "o-", label="validation")
    ax1.axvline(best_epoch, color="gray", ls="--", label=f"époque retenue ({best_epoch})")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Loss (entropie croisée pondérée)")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, val_f1, "o-", color="tab:green")
    ax2.axvline(best_epoch, color="gray", ls="--")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("F1 macro")
    ax2.set_title("F1 macro - validation (critère de sélection)")
    ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilisé : {device}")

    # --- Relecture du découpage et du modèle (aucun recalcul) -------------
    split = load_split(SPLIT_PATH)
    ckpt = torch.load(MODEL_PATH, map_location=device)
    class_names = ckpt["class_names"]
    model = ECGCNN(n_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Modèle chargé : époque {ckpt['epoch']}, F1 macro val {ckpt['val_f1']:.4f}")

    # Le modèle doit avoir été entraîné avec CE découpage
    assert ckpt["split"] == split["split"], "Mode de découpage différent"
    assert ckpt["train_units"] == split["train"], "Liste train différente de split.json"
    assert ckpt["val_units"] == split["val"], "Liste val différente de split.json"
    assert ckpt["test_units"] == split["test"], "Liste test différente de split.json"
    if split["split"] == "ds":
        assert sorted(split["test"]) == sorted(str(r) for r in DS2), "Le test n'est pas DS2 !"

    # Reconstruction des parties avec les listes ET les statistiques RR du train
    data = load_data()
    _, _, test_loader, info = build_loaders(data, split, split["rr_stats"], verbose=False)

    # Les effectifs reconstruits doivent être exactement ceux de split.json
    assert info["n_beats"] == split["n_beats"], \
        f"Effectifs différents : {info['n_beats']} vs {split['n_beats']}"
    assert info["class_counts"] == split["class_counts"], \
        f"Répartition différente : {info['class_counts']} vs {split['class_counts']}"
    print(f"split.json vérifié : effectifs identiques {info['n_beats']}\n")

    # --- Évaluation unique sur le test -----------------------------------
    y_true, y_pred = predict(model, test_loader, device)
    unit = UNIT_NAME[split["split"]]
    n_units = len(split["test"])
    print(f"Jeu de test ({'DS2' if split['split'] == 'ds' else 'sujets'}) : "
          f"{n_units} {unit}, {len(y_true)} battements")
    print("Battements par classe :",
          ", ".join(f"{c}={n}" for c, n in zip(class_names, split["class_counts"]["test"])), "\n")

    # --- Métriques -------------------------------------------------------
    labels = list(range(len(class_names)))
    prec, rec, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # Le RAPPEL par classe vient en premier : part des arythmies réellement
    # détectées. L'accuracy est trompeuse car N représente ~90 % des battements.
    lines = ["=== Rappel par classe (métrique principale) ==="]
    for c, r, n in zip(class_names, rec, support):
        lines.append(f"  {c} : rappel = {r:.3f}   ({n} battements)")
    lines.append("")
    lines.append("=== Précision par classe ===")
    for c, p in zip(class_names, prec):
        lines.append(f"  {c} : précision = {p:.3f}")
    lines.append("")
    lines.append(f"F1 macro  : {f1_macro:.4f}")
    lines.append(f"Accuracy  : {acc:.4f}   (à relativiser : classes très déséquilibrées)")
    lines.append("")
    lines.append("=== classification_report (sklearn) ===")
    lines.append(classification_report(y_true, y_pred, labels=labels,
                                       target_names=class_names, digits=4,
                                       zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    lines.append("=== Matrice de confusion (lignes = réel, colonnes = prédit) ===")
    lines.append("      " + " ".join(f"{c:>7}" for c in class_names))
    for c, row in zip(class_names, cm):
        lines.append(f"  {c:<3} " + " ".join(f"{v:>7}" for v in row))

    header = (f"Découpage : {split['split']} ({split['rule']})\n"
              f"Train : {' '.join(split['train'])}\n"
              f"Val   : {' '.join(split['val'])}\n"
              f"Test  : {' '.join(split['test'])}\n"
              f"Modèle retenu : époque {ckpt['epoch']} (F1 macro val {ckpt['val_f1']:.4f})\n"
              f"Poids de classe : "
              + ", ".join(f"{c}={w:.2f}" for c, w in zip(class_names, ckpt["class_weights"]))
              + f"\nTest : {n_units} {unit}, {len(y_true)} battements\n")
    print("\n".join(lines))
    REPORT_PATH.write_text(header + "\n" + "\n".join(lines), encoding="utf-8")

    # --- Figures ---------------------------------------------------------
    plot_confusion_matrix(cm, class_names, FIGURES / "confusion_matrix.png")
    plot_training_curves(LOG_PATH, ckpt["epoch"], FIGURES / "training_curves.png")

    print("\nFichiers produits :")
    for p in [REPORT_PATH, FIGURES / "confusion_matrix.png", FIGURES / "training_curves.png"]:
        print("  ", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
