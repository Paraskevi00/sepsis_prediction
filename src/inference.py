from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .data_utils import (
    DYNAMIC_FEATURES,
    STATIC_FEATURES,
    TARGET,
    transform_patient,
)
from .models import build_ablation_model


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


def apply_saved_platt(probabilities, calibration_state):
    """
    Apply saved Platt calibration when present.\n\n    The final all-cohort release model intentionally has no reused Platt\n    calibrator, because the evaluated calibrator belongs to the held-out\n    development checkpoint. In that case this function returns raw probabilities.
    """
    p = np.asarray(probabilities, dtype=np.float64)

    if not calibration_state:
        return p

    coef = float(calibration_state["coef"][0][0])
    intercept = float(calibration_state["intercept"][0])

    z = coef * _logit(p) + intercept
    return _sigmoid(z)


def load_final_pipeline(bundle_path, device=None):
    """
    Load the exported final-pipeline bundle and reconstruct the trained model.
    """
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bundle = torch.load(
        bundle_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "model_state_dict",
        "model_config",
        "preprocessing_stats",
        "dynamic_features",
        "static_features",
        "group_indices",
        "window_size",
        "prediction_horizon",
        "decision_threshold",
    }

    missing = required_keys.difference(bundle)
    if missing:
        raise KeyError(
            f"Pipeline bundle is missing required fields: {sorted(missing)}"
        )

    # Guard against accidental feature-order drift in the source code.
    if list(bundle["dynamic_features"]) != list(DYNAMIC_FEATURES):
        raise ValueError(
            "DYNAMIC_FEATURES in src/data_utils.py do not match the exported "
            "pipeline feature order."
        )

    if list(bundle["static_features"]) != list(STATIC_FEATURES):
        raise ValueError(
            "STATIC_FEATURES in src/data_utils.py do not match the exported "
            "pipeline feature order."
        )

    model = build_ablation_model(
        bundle.get("model_name", "full_proposed"),
        n_dynamic=len(bundle["dynamic_features"]),
        static_dim=len(bundle["static_features"]),
        group_indices=bundle["group_indices"],
        model_config=bundle["model_config"],
    )

    model.load_state_dict(bundle["model_state_dict"])
    model = model.to(device)
    model.eval()

    return bundle, model, device


def validate_patient_columns(df, require_target=False):
    required = set(DYNAMIC_FEATURES + STATIC_FEATURES)

    if require_target:
        required.add(TARGET)

    missing = sorted(required.difference(df.columns))

    if missing:
        raise ValueError(
            "Input patient file is missing required columns: "
            + ", ".join(missing)
        )


def _build_windows_from_dataframe(
    df,
    stats,
    window_size,
    prediction_horizon,
    evaluation_mode=False,
):
    """
    Convert one raw PhysioNet-style patient DataFrame into exactly the same
    value + mask + log1p(delta-time) representation used during training.

    In normal inference mode, predict every window through the latest available
    hour. In evaluation mode, stop early enough that a complete future horizon
    exists and compute the same future-horizon target used in the notebooks.
    """
    validate_patient_columns(
        df,
        require_target=evaluation_mode,
    )

    values, mask, delta, static, y = transform_patient(
        df,
        stats,
    )

    if evaluation_mode:
        last_end = len(df) - prediction_horizon - 1
    else:
        last_end = len(df) - 1

    if last_end < window_size - 1:
        return None

    end_indices = np.arange(
        window_size - 1,
        last_end + 1,
        dtype=np.int32,
    )

    X = np.empty(
        (
            len(end_indices),
            window_size,
            len(DYNAMIC_FEATURES) * 3,
        ),
        dtype=np.float32,
    )

    labels = (
        np.empty(len(end_indices), dtype=np.int8)
        if evaluation_mode
        else None
    )

    for i, end_idx in enumerate(end_indices):
        start_idx = int(end_idx) - window_size + 1

        X[i] = np.concatenate(
            [
                values[start_idx:end_idx + 1],
                mask[start_idx:end_idx + 1],
                np.log1p(
                    delta[start_idx:end_idx + 1]
                ).astype(np.float32),
            ],
            axis=1,
        )

        if evaluation_mode:
            future = y[
                end_idx + 1:
                end_idx + 1 + prediction_horizon
            ]
            labels[i] = int(future.max() == 1)

    return X, static.astype(np.float32), end_indices, labels


@torch.no_grad()
def predict_patient_dataframe(
    df,
    bundle,
    model,
    device,
    patient_id="patient",
    batch_size=256,
    evaluation_mode=False,
):
    """
    Run the complete exported preprocessing + trained-model pipeline on one
    raw PhysioNet-style patient DataFrame.
    """
    built = _build_windows_from_dataframe(
        df=df,
        stats=bundle["preprocessing_stats"],
        window_size=int(bundle["window_size"]),
        prediction_horizon=int(bundle["prediction_horizon"]),
        evaluation_mode=evaluation_mode,
    )

    if built is None:
        return pd.DataFrame(
            columns=[
                "patient_id",
                "end_idx",
                "raw_probability",
                "calibrated_probability",
                "predicted_label",
            ]
            + (["y_true"] if evaluation_mode else [])
        )

    X, static, end_indices, labels = built

    static_tensor = torch.from_numpy(static).to(
        device=device,
        dtype=torch.float32,
    )

    raw_probs = []

    for start in range(0, len(X), batch_size):
        stop = min(start + batch_size, len(X))

        x_batch = torch.from_numpy(
            X[start:stop]
        ).to(
            device=device,
            dtype=torch.float32,
        )

        static_batch = static_tensor.unsqueeze(0).expand(
            stop - start,
            -1,
        )

        logits = model(
            x_batch,
            static_batch,
        )

        raw_probs.append(
            torch.sigmoid(logits)
            .detach()
            .cpu()
            .numpy()
        )

    raw_prob = np.concatenate(raw_probs)

    calibrated_prob = apply_saved_platt(
        raw_prob,
        bundle.get("platt_calibration"),
    )

    threshold = float(
        bundle["decision_threshold"]
    )

    predicted_label = (
        raw_prob >= threshold
    ).astype(np.int8)

    out = pd.DataFrame({
        "patient_id": patient_id,
        "end_idx": end_indices,
        "raw_probability": raw_prob,
        "calibrated_probability": calibrated_prob,
        "predicted_label": predicted_label,
    })

    if evaluation_mode:
        out["y_true"] = labels

    return out


def predict_patient_file(
    patient_path,
    bundle,
    model,
    device,
    batch_size=256,
    evaluation_mode=False,
):
    patient_path = Path(patient_path)

    df = pd.read_csv(
        patient_path,
        sep="|",
    )

    return predict_patient_dataframe(
        df=df,
        bundle=bundle,
        model=model,
        device=device,
        patient_id=patient_path.stem,
        batch_size=batch_size,
        evaluation_mode=evaluation_mode,
    )


def predict_directory(
    data_dir,
    bundle,
    model,
    device,
    batch_size=256,
    evaluation_mode=False,
):
    data_dir = Path(data_dir)

    patient_files = sorted(
        data_dir.rglob("*.psv")
    )

    if not patient_files:
        raise FileNotFoundError(
            f"No .psv files found under {data_dir}"
        )

    outputs = []

    for i, patient_path in enumerate(
        patient_files,
        start=1,
    ):
        pred = predict_patient_file(
            patient_path,
            bundle,
            model,
            device,
            batch_size=batch_size,
            evaluation_mode=evaluation_mode,
        )

        if len(pred):
            pred.insert(
                1,
                "source_file",
                str(
                    patient_path.relative_to(
                        data_dir
                    )
                ),
            )
            outputs.append(pred)

        if i % 1000 == 0:
            print(
                f"Processed {i:,}/{len(patient_files):,} patients"
            )

    if not outputs:
        return pd.DataFrame()

    return pd.concat(
        outputs,
        ignore_index=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the exported sepsis-prediction pipeline on raw "
            "PhysioNet-style .psv patient files."
        )
    )

    parser.add_argument(
        "--pipeline",
        required=True,
        help="Path to final_pipeline.pt",
    )

    parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing raw .psv files",
    )

    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Output CSV path",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--evaluation-mode",
        action="store_true",
        help=(
            "Require SepsisLabel, use only windows with a complete future "
            "horizon, and include y_true exactly as in model evaluation."
        ),
    )

    args = parser.parse_args()

    bundle, model, device = load_final_pipeline(
        args.pipeline
    )

    predictions = predict_directory(
        data_dir=args.data_dir,
        bundle=bundle,
        model=model,
        device=device,
        batch_size=args.batch_size,
        evaluation_mode=args.evaluation_mode,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Saved {len(predictions):,} window predictions to {output_path}"
    )


if __name__ == "__main__":
    main()
