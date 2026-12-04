"""ISO/IEC 30107-3 error rates. Label 1 = bona fide, 0 = attack."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def bpcer(labels: np.ndarray, pred: np.ndarray) -> float:
    """Percentage of bona fide presentations classified as attacks."""
    bona = labels == 1
    return float(100.0 * np.mean(pred[bona] == 0)) if bona.any() else float("nan")


def apcer(labels: np.ndarray, pred: np.ndarray) -> float:
    """Percentage of attack presentations classified as bona fide."""
    attack = labels == 0
    return float(100.0 * np.mean(pred[attack] == 1)) if attack.any() else float("nan")


def report(labels: np.ndarray, p_bona: np.ndarray, materials: list[str]) -> dict:
    """BPCER, APCER overall and per attack material, ACER, ROC-AUC.

    Decision: bona fide when the softmax probability of the bona fide class is at least 0.5
    (equivalent to argmax for two classes).
    """
    labels = np.asarray(labels)
    pred = (np.asarray(p_bona) >= 0.5).astype(int)
    materials = np.asarray(materials)
    out = {"n_bona_fide": int((labels == 1).sum()), "n_attack": int((labels == 0).sum())}
    out["bpcer"] = bpcer(labels, pred)
    out["apcer"] = apcer(labels, pred)
    out["acer"] = (out["bpcer"] + out["apcer"]) / 2
    for m in sorted(set(materials[labels == 0])):
        keep = (labels == 1) | (materials == m)
        a = apcer(labels[keep], pred[keep])
        out[f"apcer_{m}"] = a
        out[f"acer_{m}"] = (out["bpcer"] + a) / 2
    out["roc_auc"] = float(roc_auc_score(labels, p_bona)) if len(set(labels)) == 2 else float("nan")
    return out
