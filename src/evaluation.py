from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

METRIC_ORDER = [
    "AUROC", "AUPRC", "MCC", "Balanced Accuracy",
    "Sensitivity", "Specificity", "Precision", "F1"
]


def _threshold_metrics_weighted(y_true, y_pred, sample_weight=None):
    """
    Compute all threshold-based metrics from a weighted confusion matrix.
    This supports patient-cluster bootstrap without physically duplicating rows.
    """
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
        sample_weight=sample_weight,
    )

    tn, fp, fn, tp = cm.ravel().astype(float)

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else 0.0

    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) else 0.0
    )

    balanced_accuracy = np.nanmean([sensitivity, specificity])

    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    mcc = numerator / denominator if denominator > 0 else 0.0

    return {
        "MCC": mcc,
        "Balanced Accuracy": balanced_accuracy,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision,
        "F1": f1,
    }


def classification_metrics(
    y_true,
    y_prob,
    threshold=0.5,
    sample_weight=None,
):
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int8)

    if len(np.unique(y_true)) > 1:
        auroc = roc_auc_score(
            y_true,
            y_prob,
            sample_weight=sample_weight,
        )
        auprc = average_precision_score(
            y_true,
            y_prob,
            sample_weight=sample_weight,
        )
    else:
        auroc = np.nan
        auprc = np.nan

    out = {
        "AUROC": auroc,
        "AUPRC": auprc,
    }
    out.update(
        _threshold_metrics_weighted(
            y_true,
            y_pred,
            sample_weight=sample_weight,
        )
    )

    return out


def choose_threshold(
    y_true,
    y_prob,
    method="mcc",
    n_grid=201,
):
    """
    Threshold selection on validation data only.

    The grid was reduced from 301 to 201 points because the extra resolution
    is not clinically meaningful but noticeably increases CPU time.
    """
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    metric_key = {
        "mcc": "MCC",
        "balanced_accuracy": "Balanced Accuracy",
        "f1": "F1",
    }.get(method)

    if metric_key is None:
        raise ValueError(
            "method must be one of: mcc, balanced_accuracy, f1"
        )

    thresholds = np.linspace(0.001, 0.999, n_grid)
    best_threshold = 0.5
    best_score = -np.inf

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(np.int8)
        metrics = _threshold_metrics_weighted(
            y_true,
            y_pred,
        )
        score = metrics[metric_key]

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold


def patient_level_bootstrap(
    y_true,
    y_prob,
    patient_ids,
    threshold=0.5,
    n_bootstrap=300,
    confidence_level=0.95,
    seed=42,
    return_samples=False,
):
    """
    Fast patient-cluster bootstrap.

    Instead of copying all hourly/window rows every iteration, sample patients
    with replacement and convert the sampled patient multiplicities into row
    weights. This gives the same cluster-bootstrap logic with much lower RAM
    and substantially lower Python overhead.
    """
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    patient_ids = np.asarray(patient_ids)

    if not (
        len(y_true) == len(y_prob) == len(patient_ids)
    ):
        raise ValueError(
            "y_true, y_prob and patient_ids must have equal length."
        )

    base = classification_metrics(
        y_true,
        y_prob,
        threshold=threshold,
    )

    _, inverse = np.unique(
        patient_ids,
        return_inverse=True,
    )
    n_patients = inverse.max() + 1

    rng = np.random.default_rng(seed)
    boot = {
        metric: np.empty(n_bootstrap, dtype=np.float64)
        for metric in METRIC_ORDER
    }

    for b in range(n_bootstrap):
        sampled = rng.integers(
            0,
            n_patients,
            size=n_patients,
        )

        patient_weights = np.bincount(
            sampled,
            minlength=n_patients,
        ).astype(np.float64)

        row_weights = patient_weights[inverse]

        vals = classification_metrics(
            y_true,
            y_prob,
            threshold=threshold,
            sample_weight=row_weights,
        )

        for metric in METRIC_ORDER:
            boot[metric][b] = vals[metric]

    alpha = (1 - confidence_level) / 2
    rows = []

    for metric in METRIC_ORDER:
        vals = boot[metric]
        vals = vals[np.isfinite(vals)]

        rows.append({
            "metric": metric,
            "estimate": base[metric],
            "lower": (
                np.quantile(vals, alpha)
                if len(vals) else np.nan
            ),
            "upper": (
                np.quantile(vals, 1 - alpha)
                if len(vals) else np.nan
            ),
        })

    ci_df = pd.DataFrame(rows)

    if return_samples:
        bootstrap_df = pd.DataFrame({
            metric: boot[metric]
            for metric in METRIC_ORDER
        })
        return ci_df, bootstrap_df

    return ci_df


def format_ci(
    estimate,
    lower,
    upper,
    decimals=2,
):
    return (
        f"{estimate:.{decimals}f} "
        f"[{lower:.{decimals}f}–{upper:.{decimals}f}]"
    )


def formatted_metric_row(
    model_name,
    ci_df,
    decimals=2,
):
    row = {"Model": model_name}

    for r in ci_df.itertuples(index=False):
        row[r.metric] = format_ci(
            r.estimate,
            r.lower,
            r.upper,
            decimals,
        )

    return row


def random_auprc_reference(y_true):
    return float(
        np.mean(
            np.asarray(y_true, dtype=np.int8)
        )
    )
