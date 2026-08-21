from __future__ import annotations
import math
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=False)
    ece = 0.0
    rows = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        n = int(mask.sum())
        if n == 0:
            continue
        mean_prob = float(y_prob[mask].mean())
        observed = float(y_true[mask].mean())
        weight = n / len(y_true)
        ece += weight * abs(mean_prob - observed)
        rows.append({
            "bin": bin_id, "n": n,
            "mean_probability": mean_prob,
            "observed_rate": observed,
        })
    return float(ece), pd.DataFrame(rows)

def calibration_metrics(y_true, y_prob, n_bins=10):
    ece, _ = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    return {
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "LogLoss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1-1e-7), labels=[0,1])),
        "ECE": ece,
    }

def fit_platt_scaler(y_calibration, p_calibration):
    p = np.clip(np.asarray(p_calibration, float), 1e-6, 1-1e-6)
    logits = np.log(p/(1-p)).reshape(-1,1)
    model = LogisticRegression(solver="lbfgs", max_iter=500)
    model.fit(logits, np.asarray(y_calibration, int))
    return model

def apply_platt_scaler(calibrator, probabilities):
    p = np.clip(np.asarray(probabilities, float), 1e-6, 1-1e-6)
    logits = np.log(p/(1-p)).reshape(-1,1)
    return calibrator.predict_proba(logits)[:,1]

def conformal_quantile_binary(y_calibration, p_calibration, alpha=0.10):
    y = np.asarray(y_calibration, int)
    p1 = np.asarray(p_calibration, float)
    p_true = np.where(y == 1, p1, 1-p1)
    scores = 1-p_true
    n = len(scores)
    rank = int(math.ceil((n+1)*(1-alpha)))
    rank = min(max(rank,1), n)
    return float(np.sort(scores)[rank-1])

def conformal_prediction_sets_binary(p_positive, qhat):
    p1 = np.asarray(p_positive, float)
    p0 = 1-p1
    include_0 = (1-p0) <= qhat
    include_1 = (1-p1) <= qhat
    return include_0, include_1

def conformal_summary_binary(y_true, p_positive, qhat):
    y = np.asarray(y_true, int)
    include_0, include_1 = conformal_prediction_sets_binary(p_positive, qhat)
    covered = np.where(y == 1, include_1, include_0)
    set_size = include_0.astype(int) + include_1.astype(int)
    singletons = set_size == 1
    singleton_prediction = np.where(include_1 & ~include_0, 1, 0)
    singleton_accuracy = float((singleton_prediction[singletons] == y[singletons]).mean()) if singletons.any() else np.nan
    return {
        "coverage": float(covered.mean()),
        "mean_set_size": float(set_size.mean()),
        "singleton_rate": float((set_size==1).mean()),
        "ambiguous_rate": float((set_size==2).mean()),
        "empty_rate": float((set_size==0).mean()),
        "singleton_accuracy": singleton_accuracy,
    }

def integrated_gradients(model, x, static, baseline_x=None, baseline_static=None, steps=16, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    x = x.to(device=device, dtype=torch.float32)
    static = static.to(device=device, dtype=torch.float32)
    baseline_x = torch.zeros_like(x) if baseline_x is None else baseline_x.to(device)
    baseline_static = torch.zeros_like(static) if baseline_static is None else baseline_static.to(device)
    total_grad_x = torch.zeros_like(x)
    total_grad_static = torch.zeros_like(static)
    alphas = (torch.arange(steps, device=device, dtype=torch.float32)+0.5)/steps
    for alpha in alphas:
        ix = (baseline_x + alpha*(x-baseline_x)).detach().requires_grad_(True)
        istatic = (baseline_static + alpha*(static-baseline_static)).detach().requires_grad_(True)
        logits = model(ix, istatic)
        gx, gs = torch.autograd.grad(logits.sum(), (ix, istatic))
        total_grad_x += gx
        total_grad_static += gs
    attr_x = (x-baseline_x) * (total_grad_x/steps)
    attr_static = (static-baseline_static) * (total_grad_static/steps)
    return attr_x.detach().cpu(), attr_static.detach().cpu()

def temporal_feature_attribution(attribution_x, dynamic_features):
    attr = np.asarray(attribution_x, float)
    if attr.ndim == 3:
        attr = np.mean(np.abs(attr), axis=0)
    elif attr.ndim == 2:
        attr = np.abs(attr)
    else:
        raise ValueError("Expected [B,T,C] or [T,C].")
    n = len(dynamic_features)
    values = attr[:, :n]
    mask = attr[:, n:2*n]
    delta = attr[:, 2*n:3*n]
    temporal = values + mask + delta
    return temporal, temporal.sum(axis=0)

def channel_type_attribution(attribution_x, n_dynamic):
    attr = np.asarray(attribution_x, float)
    if attr.ndim == 2:
        attr = attr[None,...]
    attr = np.abs(attr)
    return {
        "Value": float(attr[:,:,:n_dynamic].sum()),
        "Mask": float(attr[:,:,n_dynamic:2*n_dynamic].sum()),
        "DeltaTime": float(attr[:,:,2*n_dynamic:3*n_dynamic].sum()),
    }

def group_attribution(feature_scores, dynamic_features, group_indices):
    scores = np.asarray(feature_scores, float)
    rows = []
    for group, indices in group_indices.items():
        rows.append({"group": group, "attribution": float(scores[np.asarray(indices, int)].sum())})
    out = pd.DataFrame(rows)
    total = out["attribution"].sum()
    out["relative_attribution"] = out["attribution"]/total if total > 0 else 0.0
    return out.sort_values("attribution", ascending=False).reset_index(drop=True)

def top_feature_table(feature_scores, dynamic_features, top_n=15):
    out = pd.DataFrame({"feature": list(dynamic_features), "attribution": np.asarray(feature_scores, float)})
    total = out["attribution"].sum()
    out["relative_attribution"] = out["attribution"]/total if total > 0 else 0.0
    return out.sort_values("attribution", ascending=False).head(top_n).reset_index(drop=True)
