"""
train.py — Entraînement du CNN 1D + RR sur MIT-BIH (classes N, S, V, F).

Usage (depuis le dossier ecg-arythmies) :
    python src/train.py                    # DS1 (train + val par règle) / DS2 (test)
    python src/train.py --split subject    # découpage aléatoire par sujet

Le jeu de test n'est JAMAIS utilisé ici : ni pour choisir le modèle, ni pour
l'arrêt anticipé, ni pour les hyperparamètres.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dataset import SPLIT_PATH, UNIT_NAME, make_loaders
from model import ECGCNN

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MODEL_PATH = REPORTS / "best_model.pt"
LOG_PATH = REPORTS / "metrics_log.csv"

MAX_CLASS_WEIGHT = 10.0   # plafond des poids de classe


# ---------------------------------------------------------------------------
# Arguments en ligne de commande
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Entraînement CNN 1D + RR - MIT-BIH")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["ds", "subject"], default="ds",
                   help="ds = de Chazal DS1/DS2 ; subject = aléatoire par sujet")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="(--split subject uniquement) proportion de sujets en validation")
    p.add_argument("--test-fraction", type=float, default=0.2,
                   help="(--split subject uniquement) proportion de sujets en test")
    p.add_argument("--patience", type=int, default=5,
                   help="époques sans amélioration du F1 macro val avant arrêt")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Reproductibilité : mêmes graines -> mêmes résultats
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Convolutions cuDNN déterministes (un peu plus lent, mais reproductible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Poids de la loss : inverse de la fréquence, plafonné (train seulement)
# ---------------------------------------------------------------------------
def compute_class_weights(y_train, n_classes, max_weight=MAX_CLASS_WEIGHT):
    """w_c = min( n_total / (n_classes * n_c), 10 ).

    Les classes rares pèsent plus lourd, sinon le modèle prédirait « N »
    partout. Le plafond à 10 évite qu'une classe très rare (F) écrase toute
    la loss : avec 390 F sur ~38 500 battements, le poids brut vaudrait ~25.
    """
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    weights = np.minimum(counts.sum() / (n_classes * counts), max_weight)
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Une époque d'entraînement / une passe d'évaluation
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()                                   # Dropout et BatchNorm en mode train
    total_loss, n = 0.0, 0
    for xb, rrb, yb in loader:
        xb, rrb, yb = xb.to(device), rrb.to(device), yb.to(device)
        optimizer.zero_grad()                       # remise à zéro des gradients
        loss = criterion(model(xb, rrb), yb)        # propagation avant + loss
        loss.backward()                             # rétropropagation
        optimizer.step()                            # mise à jour des poids
        total_loss += loss.item() * len(yb)
        n += len(yb)
    return total_loss / n


@torch.no_grad()                                    # pas de gradient en évaluation
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n = 0.0, 0
    preds, trues = [], []
    for xb, rrb, yb in loader:
        xb, rrb, yb = xb.to(device), rrb.to(device), yb.to(device)
        logits = model(xb, rrb)
        total_loss += criterion(logits, yb).item() * len(yb)
        n += len(yb)
        preds.append(logits.argmax(1).cpu())
        trues.append(yb.cpu())
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    # F1 macro : moyenne non pondérée des F1 par classe -> chaque classe compte
    # autant, quelle que soit sa taille
    return total_loss / n, f1_score(y_true, y_pred, average="macro", zero_division=0)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    REPORTS.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilisé : {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Découpage : {args.split}\n")

    # --- Données ----------------------------------------------------------
    # Le test_loader est volontairement ignoré (« _ ») : aucune évaluation
    # sur le test pendant l'entraînement.
    train_loader, val_loader, _, info = make_loaders(
        split=args.split, batch_size=args.batch_size, val_fraction=args.val_fraction,
        test_fraction=args.test_fraction, seed=args.seed)
    class_names = info["class_names"]
    unit = UNIT_NAME[args.split]
    print(f"Train ({unit}) :", " ".join(info["train"]))
    print(f"Val   ({unit}) :", " ".join(info["val"]))
    print(f"Test  ({unit}) :", " ".join(info["test"]), " (non utilisé ici)")
    print(f"Découpage et statistiques RR sauvegardés : {SPLIT_PATH.relative_to(ROOT)}\n")

    # --- Modèle, loss pondérée, optimiseur -------------------------------
    model = ECGCNN(n_classes=len(class_names)).to(device)
    weights = compute_class_weights(info["y_train"], len(class_names))
    print(f"Poids des classes (plafond {MAX_CLASS_WEIGHT:g}) :",
          ", ".join(f"{c}={w:.2f}" for c, w in zip(class_names, weights.tolist())), "\n")
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- Boucle d'entraînement --------------------------------------------
    # Sélection et arrêt anticipé sur le F1 MACRO de validation.
    best_f1, best_epoch = -1.0, 0
    epochs_without_improvement = 0
    weight_cols = [f"weight_{c}" for c in class_names]
    weight_vals = [f"{w:.4f}" for w in weights.tolist()]

    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_f1_macro"] + weight_cols)

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_f1 = evaluate(model, val_loader, criterion, device)

            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                             f"{val_f1:.6f}"] + weight_vals)
            f.flush()  # CSV lisible même si l'on interrompt l'entraînement

            msg = (f"Époque {epoch:2d}/{args.epochs} | loss train {train_loss:.4f} "
                   f"| loss val {val_loss:.4f} | F1 macro val {val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1, best_epoch = val_f1, epoch
                epochs_without_improvement = 0
                # Poids, époque, et listes des parties (recoupées avec split.json
                # par evaluate.py)
                torch.save({
                    "model_state": model.state_dict(),
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_f1": val_f1,
                    "val_loss": val_loss,
                    "split": args.split,
                    "seed": args.seed,
                    "train_units": info["train"],
                    "val_units": info["val"],
                    "test_units": info["test"],
                    "class_weights": weights.tolist(),
                }, MODEL_PATH)
                msg += "  <- meilleur modèle sauvegardé"
            else:
                epochs_without_improvement += 1
            print(msg)

            if epochs_without_improvement >= args.patience:
                print(f"\nArrêt anticipé : F1 macro val sans amélioration depuis "
                      f"{args.patience} époques.")
                break

    print(f"\nMeilleur F1 macro val : {best_f1:.4f} (époque {best_epoch})")
    print(f"Modèle : {MODEL_PATH.relative_to(ROOT)}")
    print(f"Journal : {LOG_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
