from __future__ import annotations

import json
import shutil
import importlib.metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data_utils import (
    fit_preprocessor,
    build_window_index,
    SepsisWindowDataset,
    PatientGroupedSampler,
    DYNAMIC_FEATURES,
    STATIC_FEATURES,
)
from .feature_utils import dynamic_group_indices
from .models import build_ablation_model
from .training import (
    set_seed,
    get_device,
    compute_pos_weight,
    train_model,
)


def final_refit_full_proposed(
    full_df,
    project_root,
    proposed_config,
    *,
    epochs,
    seed=42,
    batch_size=256,
    num_workers=0,
    train_stride=2,
    window_size=12,
    prediction_horizon=6,
):
    """
    Final release refit on ALL available patients.

    IMPORTANT:
    - This is NOT used to estimate performance.
    - The architecture/hyperparameters must already be frozen.
    - No test-set tuning happens here.
    """

    project_root = Path(project_root)
    set_seed(seed)
    device = get_device()

    # Fit preprocessing on all available patients for the release model.
    stats = fit_preprocessor(full_df)

    full_idx = build_window_index(
        full_df,
        window_size=window_size,
        prediction_horizon=prediction_horizon,
        stride=train_stride,
    )

    full_ds = SepsisWindowDataset(
        full_idx,
        stats,
        window_size,
        include_mask=True,
        include_delta=True,
    )

    sampler = PatientGroupedSampler(
        full_idx,
        shuffle_patients=True,
        shuffle_within_patient=True,
        seed=seed,
    )

    loader = DataLoader(
        full_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
    )

    sample = full_ds[0]
    group_indices = dynamic_group_indices()

    model = build_ablation_model(
        "full_proposed",
        n_dynamic=len(DYNAMIC_FEATURES),
        static_dim=sample["static"].shape[0],
        group_indices=group_indices,
        model_config=proposed_config["proposed_model"],
    )

    pos_weight = compute_pos_weight(
        full_idx.label
    )

    # There is deliberately no validation loader and no early stopping.
    # We train for a fixed number of epochs determined during development.
    model = model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=proposed_config["training"]["learning_rate"],
        weight_decay=proposed_config["training"]["weight_decay"],
    )

    history = []

    for epoch in range(1, int(epochs) + 1):
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch - 1)

        model.train()
        losses = []

        for batch in loader:
            x = batch["x"].to(device)
            static = batch["static"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                x,
                static,
            )

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()

            losses.append(
                float(loss.item())
            )

        epoch_loss = float(
            np.mean(losses)
        )

        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
        })

        print(
            f"Final refit epoch {epoch:02d}/{epochs} "
            f"| train loss {epoch_loss:.4f}"
        )

    return {
        "model": model,
        "stats": stats,
        "group_indices": group_indices,
        "full_index": full_idx,
        "history": pd.DataFrame(history),
        "pos_weight": float(pos_weight),
        "device": device,
    }


def export_release_bundle(
    *,
    project_root,
    model,
    stats,
    group_indices,
    proposed_config,
    decision_threshold,
    refit_epochs,
    seed,
    window_size,
    prediction_horizon,
    train_stride,
    full_patient_count,
):
    project_root = Path(project_root)

    export_dir = (
        project_root
        / "models"
        / "final_pipeline"
    )

    export_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    portable_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    bundle = {
        "format_version": 2,
        "project": "PhysioNet 2019 early sepsis prediction",
        "model_name": "full_proposed",
        "model_state_dict": portable_state_dict,
        "preprocessing_stats": stats,
        "dynamic_features": list(DYNAMIC_FEATURES),
        "static_features": list(STATIC_FEATURES),
        "window_size": int(window_size),
        "prediction_horizon": int(prediction_horizon),
        "train_stride": int(train_stride),
        "group_indices": {
            name: list(indices)
            for name, indices in group_indices.items()
        },
        "model_config": proposed_config["proposed_model"],
        "decision_threshold": float(decision_threshold),
        "threshold_origin": (
            "Frozen validation-selected threshold from the evaluated "
            "development pipeline; not retuned on the full dataset."
        ),
        "seed": int(seed),
        "refit_epochs": int(refit_epochs),
        "full_patient_count": int(full_patient_count),
        "target_definition": (
            "positive SepsisLabel within the next 6 hours "
            "after the end of a 12-hour observation window"
        ),
        "temporal_channels": (
            "standardized values + observation mask + log1p(delta time)"
        ),
        "release_note": (
            "This model was refit on the full available cohort after "
            "model selection was frozen. It must not be used as the "
            "source of the reported held-out test metrics."
        ),
    }

    torch.save(
        bundle,
        export_dir/"final_pipeline.pt",
    )

    with open(
        export_dir/"preprocessing_stats.json",
        "w",
    ) as f:
        json.dump(
            stats,
            f,
            indent=2,
        )

    shutil.copy2(
        project_root/"config_proposed.yaml",
        export_dir/"config_proposed.yaml",
    )

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "PyYAML",
    ]

    lines = []

    for package in packages:
        try:
            version = importlib.metadata.version(
                package
            )
            lines.append(
                f"{package}=={version}"
            )
        except importlib.metadata.PackageNotFoundError:
            pass

    (
        export_dir
        / "requirements_snapshot.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return export_dir
