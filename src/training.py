from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def compute_pos_weight(labels):
    labels = np.asarray(labels)

    pos = max(1, (labels == 1).sum())
    neg = max(1, (labels == 0).sum())

    return float(neg / pos)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()

    probs = []
    ys = []
    patient_ids = []
    end_idxs = []

    for batch in loader:
        x = batch["x"].to(device)
        static = batch["static"].to(device)

        logits = model(x, static)
        p = torch.sigmoid(logits).cpu().numpy()

        probs.extend(p.tolist())
        ys.extend(batch["y"].numpy().tolist())
        patient_ids.extend(list(batch["patient_id"]))
        end_idxs.extend(
            batch["end_idx"].numpy().tolist()
        )

    return (
        np.asarray(ys, dtype=int),
        np.asarray(probs, dtype=float),
        patient_ids,
        end_idxs,
    )


def train_model(
    model,
    train_loader,
    val_loader,
    *,
    lr=3e-4,
    weight_decay=1e-5,
    epochs=20,
    patience=5,
    pos_weight=1.0,
    device=None,
    checkpoint_path=None,
    max_train_batches=None,
    max_val_batches=None,
):
    device = device or get_device()
    model = model.to(device)

    # Scalar positive-class weight for the binary 1-D output.
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            float(pos_weight),
            device=device,
            dtype=torch.float32,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_loss = float("inf")
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):

        # PatientGroupedSampler supports reproducible patient reshuffling
        # between epochs.
        sampler = getattr(
            train_loader,
            "sampler",
            None,
        )

        if (
            sampler is not None
            and hasattr(sampler, "set_epoch")
        ):
            sampler.set_epoch(epoch - 1)

        # -------------------------
        # Training
        # -------------------------
        model.train()
        train_losses = []

        for batch_i, batch in enumerate(train_loader):
            if (
                max_train_batches is not None
                and batch_i >= max_train_batches
            ):
                break

            x = batch["x"].to(device)
            static = batch["static"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x, static)
            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            optimizer.step()
            train_losses.append(loss.item())

        # -------------------------
        # Validation
        # -------------------------
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch_i, batch in enumerate(val_loader):
                if (
                    max_val_batches is not None
                    and batch_i >= max_val_batches
                ):
                    break

                x = batch["x"].to(device)
                static = batch["static"].to(device)
                y = batch["y"].to(device)

                logits = model(x, static)
                loss = criterion(logits, y)

                val_losses.append(loss.item())

        if not train_losses:
            raise RuntimeError(
                "No training batches were processed."
            )

        if not val_losses:
            raise RuntimeError(
                "No validation batches were processed."
            )

        train_loss = float(
            np.mean(train_losses)
        )
        val_loss = float(
            np.mean(val_losses)
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"Epoch {epoch:02d} | "
            f"train {train_loss:.4f} | "
            f"val {val_loss:.4f}"
        )

        # -------------------------
        # Early stopping
        # -------------------------
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            stale = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            if checkpoint_path:
                checkpoint_path = Path(
                    checkpoint_path
                )

                checkpoint_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                torch.save(
                    best_state,
                    checkpoint_path,
                )

        else:
            stale += 1

            if stale >= patience:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history
