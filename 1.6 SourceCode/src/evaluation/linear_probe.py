"""Linear Probe and Few-Shot Evaluation Engine."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from ..utils.metrics import compute_metrics


def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C_grid: Optional[List[float]] = None,
    max_iter: int = 1000,
    random_state: int = 42
) -> Tuple[Dict[str, float], float, LogisticRegression]:
    """Tunes L2-regularized logistic regression on validation set and evaluates on test set.

    Args:
        X_train: Train embeddings (N_train, D).
        y_train: Train labels (N_train,).
        X_val: Validation embeddings (N_val, D).
        y_val: Validation labels (N_val,).
        X_test: Test embeddings (N_test, D).
        y_test: Test labels (N_test,).
        C_grid: List of inverse regularization strengths.
        max_iter: Max iterations for L-BFGS solver.
        random_state: Random seed.

    Returns:
        (test_metrics, best_C, best_clf)
    """
    if C_grid is None:
        C_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]

    num_classes = len(np.unique(np.concatenate([y_train, y_val, y_test])))

    best_val_score = -float("inf")
    best_C = 1.0
    best_clf = None

    print(f"[*] Tuning Linear Probe across C in {C_grid} on validation set...")
    for c in C_grid:
        clf = LogisticRegression(
            C=c,
            max_iter=max_iter,
            solver="lbfgs",
            random_state=random_state
        )
        clf.fit(X_train, y_train)

        # Evaluate on validation set
        val_preds = clf.predict(X_val)
        val_probs = clf.predict_proba(X_val)
        val_metrics = compute_metrics(y_val, val_preds, val_probs, num_classes=num_classes)
        # Use Balanced Accuracy or Macro AUROC as selection criterion
        score = val_metrics.get("balanced_accuracy", val_metrics.get("accuracy", 0.0))

        if score > best_val_score:
            best_val_score = score
            best_C = c
            best_clf = clf

    print(f"[OK] Best C={best_C} with Val BACC={best_val_score:.4f}")

    # Retrain on Train+Val with best C, or evaluate best_clf directly on Test
    test_preds = best_clf.predict(X_test)
    test_probs = best_clf.predict_proba(X_test)
    test_metrics = compute_metrics(y_test, test_preds, test_probs, num_classes=num_classes)
    test_metrics["best_C"] = best_C
    test_metrics["val_score"] = best_val_score

    return test_metrics, best_C, best_clf


def run_few_shot_probing(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    shots: List[int] = [1, 5, 10, 20],
    seeds: List[int] = [42, 43, 44, 45, 46],
    C: float = 1.0
) -> Dict[int, Dict[str, Tuple[float, float]]]:
    """Runs stratified few-shot probing across varying shot counts and random seeds.

    Returns:
        Dictionary mapping shot -> metric_name -> (mean, std).
    """
    classes = np.unique(y_train)
    results = {}

    for k in shots:
        shot_metrics_list = []
        for seed in seeds:
            rng = np.random.RandomState(seed)
            sampled_indices = []

            for c in classes:
                c_indices = np.where(y_train == c)[0]
                if len(c_indices) < k:
                    # If class has fewer samples than k, take all
                    selected = c_indices
                else:
                    selected = rng.choice(c_indices, size=k, replace=False)
                sampled_indices.extend(selected)

            X_k = X_train[sampled_indices]
            y_k = y_train[sampled_indices]

            clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs", random_state=seed)
            clf.fit(X_k, y_k)

            test_preds = clf.predict(X_test)
            test_probs = clf.predict_proba(X_test)
            m = compute_metrics(y_test, test_preds, test_probs, num_classes=len(classes))
            shot_metrics_list.append(m)

        # Compute mean and std for each metric at shot k
        k_summary = {}
        for metric_name in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc"]:
            vals = [sm[metric_name] for sm in shot_metrics_list if not np.isnan(sm.get(metric_name, float("nan")))]
            if vals:
                k_summary[metric_name] = (float(np.mean(vals)), float(np.std(vals)))
            else:
                k_summary[metric_name] = (float("nan"), float("nan"))

        results[k] = k_summary
        print(f"[Shot {k:2d}] BACC: {k_summary['balanced_accuracy'][0]:.4f} +/- {k_summary['balanced_accuracy'][1]:.4f} | AUROC: {k_summary['macro_auroc'][0]:.4f} +/- {k_summary['macro_auroc'][1]:.4f}")

    return results
