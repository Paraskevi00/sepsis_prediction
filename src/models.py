from __future__ import annotations
import math
import torch
import torch.nn as nn




class LSTMClassifier(nn.Module):
    """Baseline LSTM used in Notebook 2."""
    def __init__(
        self,
        input_dim,
        static_dim,
        hidden_dim=64,
        num_layers=1,
        dropout=0.1,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, static):
        out, _ = self.lstm(x)
        h = out[:, -1]

        return self.head(
            torch.cat([h, static], dim=1)
        ).squeeze(1)


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x):
        if self.chomp_size <= 0:
            return x
        return x[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.downsample = (
            nn.Conv1d(in_ch, out_ch, 1)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.downsample(x))




class TCNClassifier(nn.Module):
    """Baseline TCN used in Notebook 2."""
    def __init__(
        self,
        input_dim,
        static_dim,
        channels=(64, 64),
        kernel_size=3,
        dropout=0.1,
    ):
        super().__init__()

        blocks = []
        in_ch = input_dim

        for i, out_ch in enumerate(channels):
            blocks.append(
                TemporalBlock(
                    in_ch,
                    out_ch,
                    kernel_size,
                    2 ** i,
                    dropout,
                )
            )
            in_ch = out_ch

        self.tcn = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Linear(
                channels[-1] + static_dim,
                channels[-1],
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], 1),
        )

    def forward(self, x, static):
        z = self.tcn(
            x.transpose(1, 2)
        )[:, :, -1]

        return self.head(
            torch.cat([z, static], dim=1)
        ).squeeze(1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]




class TransformerClassifier(nn.Module):
    """Baseline Transformer used in Notebook 2."""
    def __init__(
        self,
        input_dim,
        static_dim,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
    ):
        super().__init__()

        self.proj = nn.Linear(
            input_dim,
            d_model,
        )

        self.pos = PositionalEncoding(
            d_model
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
        )

        self.head = nn.Sequential(
            nn.Linear(
                d_model + static_dim,
                d_model,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x, static):
        z = self.encoder(
            self.pos(
                self.proj(x)
            )
        )

        pooled = z[:, -1]

        return self.head(
            torch.cat([pooled, static], dim=1)
        ).squeeze(1)


class InputAdapter(nn.Module):
    """
    Input x contains 3 blocks:
      values | observation mask | log(1 + delta time)

    This adapter selects which blocks are available in each ablation variant.
    """

    def __init__(self, n_dynamic, use_mask=True, use_delta=True):
        super().__init__()
        self.n_dynamic = int(n_dynamic)
        self.use_mask = bool(use_mask)
        self.use_delta = bool(use_delta)

    @property
    def output_dim(self):
        dim = self.n_dynamic
        if self.use_mask:
            dim += self.n_dynamic
        if self.use_delta:
            dim += self.n_dynamic
        return dim

    def forward(self, x):
        n = self.n_dynamic

        values = x[:, :, :n]
        mask = x[:, :, n:2*n]
        delta = x[:, :, 2*n:3*n]

        parts = [values]

        if self.use_mask:
            parts.append(mask)

        if self.use_delta:
            parts.append(delta)

        return torch.cat(parts, dim=-1)


class PhysiologicalGroupEncoder(nn.Module):
    """
    Lightweight system-aware encoder.

    Each physiological group receives the normalized VALUE channels belonging
    to that group and maps them to a small learnable embedding.

    This is deliberately simpler than a GNN so the ablation remains feasible
    on CPU.
    """

    def __init__(self, group_indices, group_embed_dim=4):
        super().__init__()

        self.group_indices = {
            name: list(indices)
            for name, indices in group_indices.items()
        }
        self.group_names = list(self.group_indices.keys())
        self.group_embed_dim = int(group_embed_dim)

        self.projections = nn.ModuleDict({
            name: nn.Linear(len(indices), self.group_embed_dim)
            for name, indices in self.group_indices.items()
        })

    @property
    def output_dim(self):
        return len(self.group_names) * self.group_embed_dim

    def forward(self, values):
        embeddings = []

        for group_name in self.group_names:
            idx = self.group_indices[group_name]
            group_values = values[:, :, idx]
            embeddings.append(
                self.projections[group_name](group_values)
            )

        return torch.cat(embeddings, dim=-1)


class ProposedSepsisModel(nn.Module):
    """
    Ablation-friendly proposed model.

    Possible components:
        values
        + mask
        + delta time
        + physiological group embeddings
            ↓
        optional TCN
            ↓
        optional Transformer
            ↓
        static/context features
            ↓
        binary risk logit
    """

    def __init__(
        self,
        n_dynamic,
        static_dim,
        group_indices,
        use_mask=True,
        use_delta=True,
        use_tcn=True,
        use_transformer=True,
        use_groups=True,
        tcn_channels=(48, 48),
        kernel_size=3,
        d_model=48,
        nhead=4,
        transformer_layers=2,
        dim_feedforward=96,
        group_embed_dim=4,
        dropout=0.1,
    ):
        super().__init__()

        self.n_dynamic = int(n_dynamic)
        self.use_groups = bool(use_groups)
        self.use_tcn = bool(use_tcn)
        self.use_transformer = bool(use_transformer)

        self.input_adapter = InputAdapter(
            n_dynamic=n_dynamic,
            use_mask=use_mask,
            use_delta=use_delta,
        )

        input_dim = self.input_adapter.output_dim

        if self.use_groups:
            self.group_encoder = PhysiologicalGroupEncoder(
                group_indices=group_indices,
                group_embed_dim=group_embed_dim,
            )
            input_dim += self.group_encoder.output_dim
        else:
            self.group_encoder = None

        if self.use_tcn:
            blocks = []
            in_ch = input_dim

            for i, out_ch in enumerate(tcn_channels):
                blocks.append(
                    TemporalBlock(
                        in_ch=in_ch,
                        out_ch=out_ch,
                        kernel_size=kernel_size,
                        dilation=2 ** i,
                        dropout=dropout,
                    )
                )
                in_ch = out_ch

            self.tcn = nn.Sequential(*blocks)
            temporal_dim = tcn_channels[-1]
        else:
            self.tcn = None
            temporal_dim = input_dim

        if self.use_transformer:
            self.transformer_projection = nn.Linear(
                temporal_dim,
                d_model,
            )
            self.positional = PositionalEncoding(d_model)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )

            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=transformer_layers,
            )
            final_temporal_dim = d_model
        else:
            self.transformer_projection = None
            self.positional = None
            self.transformer = None
            final_temporal_dim = temporal_dim

        hidden = max(32, final_temporal_dim)

        self.head = nn.Sequential(
            nn.Linear(final_temporal_dim + static_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, static):
        adapted = self.input_adapter(x)

        if self.use_groups:
            values = x[:, :, :self.n_dynamic]
            group_embeddings = self.group_encoder(values)

            z = torch.cat(
                [adapted, group_embeddings],
                dim=-1,
            )
        else:
            z = adapted

        if self.use_tcn:
            z = self.tcn(
                z.transpose(1, 2)
            ).transpose(1, 2)

        if self.use_transformer:
            z = self.transformer_projection(z)
            z = self.positional(z)
            z = self.transformer(z)

        pooled = z[:, -1]

        return self.head(
            torch.cat([pooled, static], dim=1)
        ).squeeze(1)


def build_ablation_model(
    variant,
    *,
    n_dynamic,
    static_dim,
    group_indices,
    model_config,
):
    common = dict(
        n_dynamic=n_dynamic,
        static_dim=static_dim,
        group_indices=group_indices,
        tcn_channels=tuple(model_config["tcn_channels"]),
        kernel_size=model_config["kernel_size"],
        d_model=model_config["d_model"],
        nhead=model_config["nhead"],
        transformer_layers=model_config["transformer_layers"],
        dim_feedforward=model_config["dim_feedforward"],
        group_embed_dim=model_config["group_embed_dim"],
        dropout=model_config["dropout"],
    )

    variants = {
        "transformer_values": dict(
            use_mask=False,
            use_delta=False,
            use_tcn=False,
            use_transformer=True,
            use_groups=False,
        ),
        "transformer_mask": dict(
            use_mask=True,
            use_delta=False,
            use_tcn=False,
            use_transformer=True,
            use_groups=False,
        ),
        "transformer_mask_delta": dict(
            use_mask=True,
            use_delta=True,
            use_tcn=False,
            use_transformer=True,
            use_groups=False,
        ),
        "tcn_transformer": dict(
            use_mask=False,
            use_delta=False,
            use_tcn=True,
            use_transformer=True,
            use_groups=False,
        ),
        "tcn_transformer_mask": dict(
            use_mask=True,
            use_delta=False,
            use_tcn=True,
            use_transformer=True,
            use_groups=False,
        ),
        "tcn_transformer_mask_delta": dict(
            use_mask=True,
            use_delta=True,
            use_tcn=True,
            use_transformer=True,
            use_groups=False,
        ),
        "full_proposed": dict(
            use_mask=True,
            use_delta=True,
            use_tcn=True,
            use_transformer=True,
            use_groups=True,
        ),
    }

    if variant not in variants:
        raise ValueError(f"Unknown ablation variant: {variant}")

    return ProposedSepsisModel(
        **common,
        **variants[variant],
    )
