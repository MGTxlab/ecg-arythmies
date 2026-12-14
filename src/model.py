"""
model.py — CNN 1D + intervalles RR pour classer un battement cardiaque.

Entrées :
  x  : (batch, 1, 360) -> forme du battement (1 dérivation, 1 s à 360 Hz)
  rr : (batch, 3)      -> rr_prev, rr_next, rr_ratio (le RYTHME autour du battement)
Sortie : (batch, 4)    -> un score (logit) par classe N, S, V, F

Pourquoi deux entrées ? Un battement S a souvent une forme presque normale :
ce qui le distingue, c'est qu'il arrive trop tôt. La forme seule ne suffit
donc pas ; les intervalles RR apportent cette information de rythme.
"""

import torch
import torch.nn as nn


class ECGCNN(nn.Module):
    def __init__(self, n_classes=4, n_rr=3, dropout=0.3):
        super().__init__()

        # Branche CNN : extrait 64 caractéristiques de la FORME du battement.
        # Chaque bloc : convolution (motifs locaux : QRS, ondes P et T) +
        # BatchNorm (stabilise) + ReLU (non-linéarité) + MaxPool (longueur / 2).
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),                       # (16, 360) -> (16, 180)

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),                       # (32, 180) -> (32, 90)

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),                       # (64, 90) -> (64, 45)

            nn.Flatten(),                          # 64 x 45 = 2880
            nn.Dropout(dropout),                   # éteint 30 % des neurones (anti-surapprentissage)
            nn.Linear(64 * 45, 64),
            nn.ReLU(),                             # -> 64 caractéristiques de forme
        )

        # Tête de classification : forme (64) + rythme (3) = 67 valeurs -> 4 classes.
        # Pas de softmax : CrossEntropyLoss l'applique elle-même.
        self.head = nn.Linear(64 + n_rr, n_classes)

    def forward(self, x, rr):
        shape_features = self.cnn(x)                        # (batch, 64)
        combined = torch.cat([shape_features, rr], dim=1)   # (batch, 67)
        return self.head(combined)                          # (batch, 4)


if __name__ == "__main__":
    # Vérification des tailles et du nombre de paramètres
    model = ECGCNN()
    x, rr = torch.randn(8, 1, 360), torch.rand(8, 3)
    print("Après CNN :", tuple(model.cnn(x).shape))   # attendu (8, 64)
    out = model(x, rr)
    print("Sortie    :", tuple(out.shape))            # attendu (8, 4)
    assert out.shape == (8, 4)
    print("Paramètres :", sum(p.numel() for p in model.parameters()))
