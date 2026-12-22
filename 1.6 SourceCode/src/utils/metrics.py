"""Medical Evaluation Metrics Suite for Zero-Shot and Linear Probe Benchmarking.

Includes:
- Macro AUROC (One-vs-Rest)
- Macro AUPRC / PR-AUC (Average Precision Score OvR)
- Balanced Accuracy (BACC)
- Macro F1-Score
- Top-1 Accuracy
- Per-class Sensitivity & Specificity
"""

from typing import Dict, Optional, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """Computes comprehensive classification metrics.

    Args:
        y_true: Ground truth labels, 1D array of shape (N,).
        y_pred: Predicted class indices, 1D array of shape (N,).
        y_prob: Predicted probability distributions, shape (N, C) or (N,).
        num_classes: Total number of classes.

    Returns:
        Dictionary of computed scalar metrics.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if num_classes is None:
        num_classes = len(np.unique(y_true))

    metrics: Dict[str, float] = {}

    # 1. Top-1 Accuracy
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

    # 2. Balanced Accuracy (BACC)
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

    # 3. Macro F1-Score
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # 4. Probabilistic Metrics: AUROC & AUPRC (if probabilities are supplied)
    if y_prob is not None:
        y_prob = np.asarray(y_prob)

        try:
            if num_classes == 2:
                # Binary classification
                # Ensure 1D probability for the positive class (class 1)
                prob_col = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] >= 2 else y_prob.ravel()
                metrics["macro_auroc"] = float(roc_auc_score(y_true, prob_col))
                metrics["macro_auprc"] = float(average_precision_score(y_true, prob_col))
            else:
                # Multi-class classification (One-vs-Rest)
                # Binarize labels for sklearn multi-class roc_auc_score
                from sklearn.preprocessing import label_binarize
                classes = list(range(num_classes))
                y_true_bin = label_binarize(y_true, classes=classes)

                # AUROC OvR Macro
                metrics["macro_auroc"] = float(
                    roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
                )
                # AUPRC OvR Macro
                metrics["macro_auprc"] = float(
                    average_precision_score(y_true_bin, y_prob, average="macro")
                )
        except Exception as e:
            metrics["macro_auroc"] = float("nan")
            metrics["macro_auprc"] = float("nan")
            metrics["auc_calc_note"] = str(e)
    else:
        metrics["macro_auroc"] = float("nan")
        metrics["macro_auprc"] = float("nan")

    return metrics


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[list] = None) -> np.ndarray:
    """Computes the confusion matrix."""
    return confusion_matrix(y_true, y_pred, labels=labels)
