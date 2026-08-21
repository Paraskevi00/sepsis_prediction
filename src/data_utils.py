from __future__ import annotations
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Sampler

DYNAMIC_FEATURES = [
    "HR","O2Sat","Temp","SBP","MAP","DBP","Resp","EtCO2","BaseExcess","HCO3",
    "FiO2","pH","PaCO2","SaO2","AST","BUN","Alkalinephos","Calcium","Chloride",
    "Creatinine","Bilirubin_direct","Glucose","Lactate","Magnesium","Phosphate",
    "Potassium","Bilirubin_total","TroponinI","Hct","Hgb","PTT","WBC",
    "Fibrinogen","Platelets"
]
STATIC_FEATURES = ["Age","Gender","Unit1","Unit2","HospAdmTime"]
TIME_FEATURES = ["ICULOS"]
TARGET = "SepsisLabel"
EXPECTED_COLUMNS = DYNAMIC_FEATURES + STATIC_FEATURES + TIME_FEATURES + [TARGET]

def read_patient(path, validate_columns=True):
    """
    Read one PhysioNet patient file.

    Training/EDA files are expected to contain the complete Challenge schema.
    Set validate_columns=False only for explicit inspection/debugging.
    """
    df = pd.read_csv(path, sep="|")

    if validate_columns:
        missing = [
            column
            for column in EXPECTED_COLUMNS
            if column not in df.columns
        ]
        if missing:
            raise ValueError(
                f"{path}: missing columns {missing}"
            )

    return df

def discover_patient_files(raw_dir):
    raw_dir = Path(raw_dir)
    rows = []
    for folder, site in [("training_setA","A"), ("training_setB","B")]:
        d = raw_dir / folder
        if not d.exists():
            warnings.warn(f"Missing folder: {d}")
            continue
        rows.extend({"patient_id":p.stem, "site":site, "path":str(p)}
                    for p in sorted(d.glob("*.psv")))
    out = pd.DataFrame(rows)
    if out.empty:
        raise FileNotFoundError(
            f"No .psv files found in {raw_dir}. Expected training_setA and training_setB."
        )
    if out["patient_id"].duplicated().any():
        raise ValueError("Duplicate patient IDs detected.")
    return out.reset_index(drop=True)


def validate_dataset(files, n_check=30, seed=42):
    sample = files.sample(min(n_check, len(files)), random_state=seed)
    rows = []
    for r in sample.itertuples(index=False):
        df = read_patient(r.path, validate_columns=False)
        rows.append({
            "patient_id":r.patient_id, "site":r.site, "hours":len(df),
            "n_columns":len(df.columns), "has_target":TARGET in df.columns,
            "columns_match":list(df.columns) == EXPECTED_COLUMNS
        })
    return pd.DataFrame(rows)


def build_patient_index(files):
    """Scan ALL discovered patients and create patient-level metadata."""
    rows = []
    for i, r in enumerate(files.itertuples(index=False), start=1):
        df = read_patient(r.path)
        y = df[TARGET].fillna(0).astype(int).to_numpy()
        pos = np.flatnonzero(y == 1)
        first = int(pos[0]) if len(pos) else np.nan
        first_iculos = (
            float(df.iloc[first]["ICULOS"])
            if len(pos) and pd.notna(df.iloc[first]["ICULOS"]) else np.nan
        )
        rows.append({
            "patient_id":r.patient_id, "site":r.site, "path":r.path,
            "n_hours":len(df), "ever_septic":int(y.max() == 1),
            "positive_hours":int(y.sum()),
            "first_positive_row":first,
            "first_positive_iculos":first_iculos
        })
        if i % 5000 == 0:
            print(f"Indexed {i:,}/{len(files):,} patients")
    return pd.DataFrame(rows)


def compute_feature_missingness(files):
    """Compute missingness across ALL hourly observations without concatenating them."""
    missing = pd.Series(0, index=EXPECTED_COLUMNS, dtype="int64")
    total = 0
    for i, r in enumerate(files.itertuples(index=False), start=1):
        df = read_patient(r.path)
        total += len(df)
        missing += df[EXPECTED_COLUMNS].isna().sum().astype("int64")
        if i % 5000 == 0:
            print(f"Missingness scan: {i:,}/{len(files):,} patients")
    out = pd.DataFrame({
        "feature":EXPECTED_COLUMNS,
        "missing_count":missing.values,
        "total_rows":total
    })
    out["missing_pct"] = 100*out["missing_count"]/total
    return out.sort_values("missing_pct", ascending=False).reset_index(drop=True)


def collect_eda_sample(files, features, max_patients_per_site=1000, seed=42):
    """
    Sampling is used ONLY to keep visualization dataframes/plots manageable.
    It does not change cohort statistics, missingness, splits, or saved metadata.
    """
    chunks = []
    for site, g in files.groupby("site"):
        chosen = g.sample(min(max_patients_per_site, len(g)), random_state=seed)
        for r in chosen.itertuples(index=False):
            df = read_patient(r.path)
            keep = list(dict.fromkeys(list(features)+[TARGET,"ICULOS"]))
            x = df[keep].copy()
            x["patient_id"], x["site"] = r.patient_id, site
            chunks.append(x)
    return pd.concat(chunks, ignore_index=True)


def create_patient_splits(patient_index, train_size=.70, val_size=.15, test_size=.15, seed=42):
    if not np.isclose(train_size+val_size+test_size, 1):
        raise ValueError("Split proportions must sum to 1.")
    df = patient_index.copy()
    strat = df["site"].astype(str)+"_"+df["ever_septic"].astype(str)
    train, temp = train_test_split(df, train_size=train_size, stratify=strat, random_state=seed)
    temp_strat = temp["site"].astype(str)+"_"+temp["ever_septic"].astype(str)
    val, test = train_test_split(
        temp, train_size=val_size/(val_size+test_size),
        stratify=temp_strat, random_state=seed
    )
    mapping = {**{x:"train" for x in train.patient_id},
               **{x:"val" for x in val.patient_id},
               **{x:"test" for x in test.patient_id}}
    df["split"] = df["patient_id"].map(mapping)
    return df


def split_summary(df):
    return (df.groupby(["split","site"])
            .agg(patients=("patient_id","nunique"),
                 septic_patients=("ever_septic","sum"),
                 sepsis_prevalence=("ever_septic","mean"),
                 median_hours=("n_hours","median"))
            .reset_index())


def compute_hour_level_class_balance(files):
    """
    Count negative and positive SepsisLabel hours across the complete cohort.

    Returns a one-row DataFrame with:
    total_hours, negative_hours, positive_hours, positive_hour_pct.
    """
    total_hours = 0
    positive_hours = 0

    for i, r in enumerate(files.itertuples(index=False), start=1):
        df = read_patient(r.path)
        y = df[TARGET].fillna(0).astype(int)
        total_hours += len(y)
        positive_hours += int(y.sum())

        if i % 5000 == 0:
            print(f"Hourly-label scan: {i:,}/{len(files):,} patients")

    negative_hours = total_hours - positive_hours

    return pd.DataFrame([{
        "total_hours": int(total_hours),
        "negative_hours": int(negative_hours),
        "positive_hours": int(positive_hours),
        "positive_hour_pct": 100 * positive_hours / total_hours,
    }])


def compute_measurement_patterns_by_sepsis_status(files, patient_index):
    """
    Compare feature missingness and measurement frequency between patients who
    ever become septic and patients who never become septic.

    The status is PATIENT-LEVEL (`ever_septic`), while missingness is counted
    across that patient's hourly observations.

    Measurement frequency is reported as mean measurements per patient-day
    (24 recorded ICU hours), which adjusts for different record lengths.

    Returns
    -------
    missingness_by_status : DataFrame
        feature, nonseptic_missing_pct, septic_missing_pct, difference_pp

    frequency_by_status : DataFrame
        feature, nonseptic_measurements_per_day, septic_measurements_per_day,
        difference_per_day
    """
    status_map = patient_index.set_index("patient_id")["ever_septic"].to_dict()

    features = [c for c in EXPECTED_COLUMNS if c != TARGET]

    missing = {
        0: pd.Series(0, index=features, dtype="int64"),
        1: pd.Series(0, index=features, dtype="int64"),
    }
    total_rows = {0: 0, 1: 0}

    # Per-patient measurement-rate rows; these are small (~40k × features).
    frequency_rows = []

    for i, r in enumerate(files.itertuples(index=False), start=1):
        status = int(status_map[r.patient_id])
        df = read_patient(r.path)

        total_rows[status] += len(df)
        missing[status] += df[features].isna().sum().astype("int64")

        recorded_days = max(len(df) / 24.0, 1 / 24.0)
        observed_counts = df[features].notna().sum()

        row = {
            "patient_id": r.patient_id,
            "ever_septic": status,
        }
        for feature in features:
            row[feature] = observed_counts[feature] / recorded_days
        frequency_rows.append(row)

        if i % 5000 == 0:
            print(f"Measurement-pattern scan: {i:,}/{len(files):,} patients")

    missingness_by_status = pd.DataFrame({
        "feature": features,
        "nonseptic_missing_pct": [
            100 * missing[0][f] / total_rows[0] for f in features
        ],
        "septic_missing_pct": [
            100 * missing[1][f] / total_rows[1] for f in features
        ],
    })
    missingness_by_status["difference_pp"] = (
        missingness_by_status["septic_missing_pct"]
        - missingness_by_status["nonseptic_missing_pct"]
    )
    missingness_by_status["abs_difference_pp"] = (
        missingness_by_status["difference_pp"].abs()
    )
    missingness_by_status = missingness_by_status.sort_values(
        "abs_difference_pp", ascending=False
    ).reset_index(drop=True)

    frequency_df = pd.DataFrame(frequency_rows)
    grouped = frequency_df.groupby("ever_septic")[features].mean().T

    frequency_by_status = pd.DataFrame({
        "feature": features,
        "nonseptic_measurements_per_day": grouped[0].values,
        "septic_measurements_per_day": grouped[1].values,
    })
    frequency_by_status["difference_per_day"] = (
        frequency_by_status["septic_measurements_per_day"]
        - frequency_by_status["nonseptic_measurements_per_day"]
    )
    frequency_by_status["abs_difference_per_day"] = (
        frequency_by_status["difference_per_day"].abs()
    )
    frequency_by_status = frequency_by_status.sort_values(
        "abs_difference_per_day", ascending=False
    ).reset_index(drop=True)

    return missingness_by_status, frequency_by_status


def load_split_table(project_root):
    path = Path(project_root) / "data" / "splits" / "patient_splits.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run 01_EDA.ipynb first and save patient_splits.csv."
        )
    return pd.read_csv(path)

def make_debug_split(split_df, max_patients, seed=42):
    """
    Reproducible subset stratified jointly by site and patient-level sepsis status.
    Used only by training notebooks when FAST_RUN=True.
    """
    if len(split_df) <= max_patients:
        return split_df.copy()

    work = split_df.copy()
    work["_stratum"] = work["site"].astype(str) + "_" + work["ever_septic"].astype(str)

    pieces = []
    counts = work["_stratum"].value_counts(normalize=True)
    allocated = 0
    strata = list(counts.items())

    for i, (stratum, frac) in enumerate(strata):
        g = work[work["_stratum"] == stratum]
        if i == len(strata)-1:
            n = min(max_patients - allocated, len(g))
        else:
            n = min(max(1, round(max_patients * frac)), len(g))
            allocated += n
        pieces.append(g.sample(n=n, random_state=seed+i))

    out = pd.concat(pieces, ignore_index=True).drop(columns="_stratum")
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)

def fit_preprocessor(train_split):
    """
    Fit medians and scaling statistics on TRAIN PATIENTS ONLY.
    Statistics are estimated from observed values only.
    """
    sums = pd.Series(0.0, index=DYNAMIC_FEATURES)
    sqs = pd.Series(0.0, index=DYNAMIC_FEATURES)
    counts = pd.Series(0, index=DYNAMIC_FEATURES, dtype="int64")
    observed_values = {f: [] for f in DYNAMIC_FEATURES}

    static_rows = []

    for r in train_split.itertuples(index=False):
        df = read_patient(r.path)

        for f in DYNAMIC_FEATURES:
            x = pd.to_numeric(df[f], errors="coerce").dropna().astype(float)
            if len(x):
                # Keep chunks for exact median. 1.55M rows overall is still manageable feature-wise.
                observed_values[f].append(x.to_numpy())
                sums[f] += x.sum()
                sqs[f] += (x*x).sum()
                counts[f] += len(x)

        static_rows.append(df.iloc[0][STATIC_FEATURES])

    medians = {}
    means = {}
    stds = {}

    for f in DYNAMIC_FEATURES:
        vals = np.concatenate(observed_values[f]) if observed_values[f] else np.array([0.0])
        medians[f] = float(np.nanmedian(vals))
        means[f] = float(np.nanmean(vals))
        sd = float(np.nanstd(vals))
        stds[f] = sd if sd > 1e-8 else 1.0

    static_df = pd.DataFrame(static_rows)
    static_medians = static_df.median(numeric_only=True).to_dict()
    static_means = static_df.fillna(static_medians).mean(numeric_only=True).to_dict()
    static_stds = static_df.fillna(static_medians).std(numeric_only=True).replace(0,1).fillna(1).to_dict()

    return {
        "dynamic_medians": medians,
        "dynamic_means": means,
        "dynamic_stds": stds,
        "static_medians": {k: float(v) for k,v in static_medians.items()},
        "static_means": {k: float(v) for k,v in static_means.items()},
        "static_stds": {k: float(v) for k,v in static_stds.items()},
    }

def _delta_time(mask):
    """
    mask: [T,F] with 1 for observed.
    Returns hours since last observation for each feature.
    """
    T, F = mask.shape
    delta = np.zeros((T,F), dtype=np.float32)
    last = np.full(F, np.nan)
    for t in range(T):
        for f in range(F):
            if mask[t,f] == 1:
                delta[t,f] = 0.0
                last[f] = t
            else:
                delta[t,f] = 0.0 if np.isnan(last[f]) else float(t-last[f])
    return delta

def transform_patient(df, stats):
    raw = df[DYNAMIC_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    mask = (~np.isnan(raw)).astype(np.float32)
    delta = _delta_time(mask)

    med = np.array([stats["dynamic_medians"][f] for f in DYNAMIC_FEATURES], dtype=np.float32)
    mean = np.array([stats["dynamic_means"][f] for f in DYNAMIC_FEATURES], dtype=np.float32)
    std = np.array([stats["dynamic_stds"][f] for f in DYNAMIC_FEATURES], dtype=np.float32)

    values = np.where(np.isnan(raw), med, raw)
    values = (values - mean) / std

    first = df.iloc[0]
    static = []
    for f in STATIC_FEATURES:
        val = pd.to_numeric(pd.Series([first[f]]), errors="coerce").iloc[0]
        if pd.isna(val):
            val = stats["static_medians"].get(f, 0.0)
        mu = stats["static_means"].get(f, 0.0)
        sd = stats["static_stds"].get(f, 1.0) or 1.0
        static.append((float(val)-mu)/sd)

    if TARGET in df.columns:
        y = (
            df[TARGET]
            .fillna(0)
            .astype(np.int64)
            .to_numpy()
        )
    else:
        # Inference on new patients does not require SepsisLabel.
        # A zero placeholder preserves the transform_patient return signature;
        # labels are ignored when evaluation_mode=False.
        y = np.zeros(len(df), dtype=np.int64)
    return values.astype(np.float32), mask, delta, np.asarray(static, np.float32), y


def build_window_index(split_df, window_size=12, prediction_horizon=6, stride=1):
    """
    Observe data through end_idx and predict whether SepsisLabel becomes
    positive within the NEXT prediction_horizon hours.
    """
    rows = []
    for r in split_df.itertuples(index=False):
        df = read_patient(r.path)
        y = df[TARGET].fillna(0).astype(int).to_numpy()

        last_valid_end = len(df) - prediction_horizon - 1
        if last_valid_end < window_size - 1:
            continue

        for end_idx in range(window_size - 1, last_valid_end + 1, stride):
            future = y[end_idx + 1:end_idx + 1 + prediction_horizon]
            rows.append({
                "patient_id": r.patient_id,
                "path": r.path,
                "site": r.site,
                "end_idx": end_idx,
                "label": int(future.max() == 1),
            })
    return pd.DataFrame(rows)


class PatientGroupedSampler(Sampler):
    """
    Yield training-window indices grouped by patient.

    Patient order is shuffled every epoch, but windows belonging to the same
    patient remain adjacent. This allows SepsisWindowDataset to reuse its
    transformed-patient cache instead of repeatedly re-reading and transforming
    the same .psv file after global window shuffling.

    Validation and test loaders do not need this sampler because their window
    indices are already generated patient-by-patient and are not shuffled.
    """

    def __init__(
        self,
        window_index,
        shuffle_patients=True,
        shuffle_within_patient=True,
        seed=42,
    ):
        self.window_index = window_index.reset_index(drop=True)
        self.shuffle_patients = bool(shuffle_patients)
        self.shuffle_within_patient = bool(shuffle_within_patient)
        self.seed = int(seed)
        self.epoch = 0

        grouped = self.window_index.groupby(
            "patient_id",
            sort=False
        ).indices

        self.patient_ids = list(grouped.keys())
        self.patient_to_indices = {
            patient_id: np.asarray(indices, dtype=np.int64)
            for patient_id, indices in grouped.items()
        }

    def __len__(self):
        return len(self.window_index)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        patient_ids = self.patient_ids.copy()

        if self.shuffle_patients:
            rng.shuffle(patient_ids)

        for patient_id in patient_ids:
            indices = self.patient_to_indices[patient_id].copy()

            if self.shuffle_within_patient:
                rng.shuffle(indices)

            for idx in indices:
                yield int(idx)


class SepsisWindowDataset(Dataset):
    def __init__(self, window_index, stats, window_size=12, include_mask=True, include_delta=True):
        self.index = window_index.reset_index(drop=True)
        self.stats = stats
        self.window_size = int(window_size)
        self.include_mask = include_mask
        self.include_delta = include_delta
        self._cache = {}

    def __len__(self):
        return len(self.index)

    def _get_patient(self, path):
        if path not in self._cache:
            df = read_patient(path)
            self._cache[path] = transform_patient(df, self.stats)
            # modest cache guard
            if len(self._cache) > 128:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[path]

    def __getitem__(self, idx):
        row = self.index.iloc[idx]
        values, mask, delta, static, y = self._get_patient(row.path)
        end = int(row.end_idx)
        start = end - self.window_size + 1

        parts = [values[start:end+1]]
        if self.include_mask:
            parts.append(mask[start:end+1])
        if self.include_delta:
            # log1p limits very large gaps while preserving recency information
            parts.append(np.log1p(delta[start:end+1]).astype(np.float32))

        x = np.concatenate(parts, axis=1).astype(np.float32)

        return {
            "x": torch.from_numpy(x),
            "static": torch.from_numpy(static),
            "y": torch.tensor(float(row.label), dtype=torch.float32),
            "patient_id": row.patient_id,
            "end_idx": end
        }


def build_tabular_features(
    split_df,
    stats,
    window_size=12,
    prediction_horizon=6,
    stride=1,
):
    """
    Memory-efficient tabular representation for Logistic Regression/XGBoost.

    The old implementation accumulated hundreds of thousands of Python
    dictionaries and then converted them to a DataFrame. On the full cohort
    this could require >1 GB of temporary object memory.

    This implementation preallocates a float32 matrix instead.

    Target:
        positive SepsisLabel within the NEXT prediction_horizon hours.
    """
    numeric_feature_names = []

    for f in DYNAMIC_FEATURES:
        numeric_feature_names.extend([
            f"{f}_last",
            f"{f}_mean",
            f"{f}_min",
            f"{f}_max",
            f"{f}_slope",
            f"{f}_observed_frac",
        ])

    numeric_feature_names.extend(
        [f"static_{f}" for f in STATIC_FEATURES]
    )

    # Exact number of windows, using n_hours already stored in patient_splits.csv.
    n_rows = 0

    for r in split_df.itertuples(index=False):
        n_hours = int(r.n_hours)
        last_valid_end = n_hours - prediction_horizon - 1

        if last_valid_end >= window_size - 1:
            n_rows += (
                (last_valid_end - (window_size - 1)) // stride
            ) + 1

    n_features = len(numeric_feature_names)

    X = np.empty((n_rows, n_features), dtype=np.float32)
    labels = np.empty(n_rows, dtype=np.int8)
    end_indices = np.empty(n_rows, dtype=np.int32)
    patient_ids = np.empty(n_rows, dtype=object)
    sites = np.empty(n_rows, dtype=object)

    row_idx = 0

    for i, r in enumerate(split_df.itertuples(index=False), start=1):
        df = read_patient(r.path)
        values, mask, delta, static, y = transform_patient(df, stats)

        last_valid_end = len(df) - prediction_horizon - 1

        if last_valid_end < window_size - 1:
            continue

        for end_idx in range(
            window_size - 1,
            last_valid_end + 1,
            stride
        ):
            start_idx = end_idx - window_size + 1

            future = y[
                end_idx + 1:
                end_idx + 1 + prediction_horizon
            ]

            v = values[start_idx:end_idx + 1]
            m = mask[start_idx:end_idx + 1]

            k = 0

            for j in range(len(DYNAMIC_FEATURES)):
                col = v[:, j]

                X[row_idx, k] = col[-1]
                k += 1

                X[row_idx, k] = col.mean()
                k += 1

                X[row_idx, k] = col.min()
                k += 1

                X[row_idx, k] = col.max()
                k += 1

                X[row_idx, k] = col[-1] - col[0]
                k += 1

                X[row_idx, k] = m[:, j].mean()
                k += 1

            X[
                row_idx,
                k:k + len(STATIC_FEATURES)
            ] = static

            labels[row_idx] = int(future.max() == 1)
            end_indices[row_idx] = end_idx
            patient_ids[row_idx] = r.patient_id
            sites[row_idx] = r.site

            row_idx += 1

        if i % 5000 == 0:
            print(
                f"Tabular features: "
                f"{i:,}/{len(split_df):,} patients"
            )

    # Defensive trim if file lengths ever differ from stored metadata.
    X = X[:row_idx]
    labels = labels[:row_idx]
    end_indices = end_indices[:row_idx]
    patient_ids = patient_ids[:row_idx]
    sites = sites[:row_idx]

    numeric_df = pd.DataFrame(
        X,
        columns=numeric_feature_names
    )

    meta_df = pd.DataFrame({
        "patient_id": patient_ids,
        "site": sites,
        "label": labels,
        "end_idx": end_indices,
    })

    return pd.concat(
        [meta_df, numeric_df],
        axis=1
    )
