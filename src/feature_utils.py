from __future__ import annotations

from .data_utils import DYNAMIC_FEATURES


# Physiological groups used by the proposed model and interpretability analysis.
# Context/static variables are listed separately so EDA can document the complete
# clinical representation without passing non-dynamic variables to the temporal
# group encoder.
FEATURE_GROUPS = {
    "cardiovascular": ["HR", "SBP", "MAP", "DBP"],
    "respiratory": ["O2Sat", "Resp", "EtCO2", "FiO2", "PaCO2", "SaO2"],
    "renal": ["Creatinine", "BUN"],
    "hepatic": [
        "Bilirubin_total",
        "Bilirubin_direct",
        "AST",
        "Alkalinephos",
    ],
    "hematologic_coagulation": [
        "Platelets",
        "PTT",
        "Fibrinogen",
        "WBC",
        "Hgb",
        "Hct",
    ],
    "metabolic_acid_base": [
        "Lactate",
        "Glucose",
        "pH",
        "HCO3",
        "BaseExcess",
        "Calcium",
        "Chloride",
        "Magnesium",
        "Phosphate",
        "Potassium",
    ],
    "general_physiology": ["Temp", "TroponinI"],
    "demographic_static": ["Age", "Gender"],
    "clinical_context": ["Unit1", "Unit2", "HospAdmTime"],
    "time_context": ["ICULOS"],
}

# Backward-compatible alias retained for earlier EDA code.
ORGAN_GROUPS = FEATURE_GROUPS

EDA_FEATURES = [
    "HR",
    "MAP",
    "Resp",
    "O2Sat",
    "Lactate",
    "Creatinine",
    "WBC",
    "Platelets",
]


def dynamic_group_indices():
    """
    Return indices for groups that contain dynamic model inputs.

    Static/context-only groups are automatically excluded because their features
    are not members of DYNAMIC_FEATURES.
    """
    feature_index = {
        feature: index
        for index, feature in enumerate(DYNAMIC_FEATURES)
    }

    output = {}

    for group_name, features in FEATURE_GROUPS.items():
        indices = [
            feature_index[feature]
            for feature in features
            if feature in feature_index
        ]

        if indices:
            output[group_name] = indices

    return output


def feature_to_group():
    mapping = {}

    for group, features in FEATURE_GROUPS.items():
        for feature in features:
            mapping.setdefault(feature, []).append(group)

    return mapping


def feature_to_organ():
    """Backward-compatible alias used by earlier notebook code."""
    return feature_to_group()


def feature_group_table():
    import pandas as pd

    rows = []

    for group_name, features in FEATURE_GROUPS.items():
        for feature in features:
            rows.append({
                "feature_group": group_name,
                "feature": feature,
            })

    return pd.DataFrame(rows)


def organ_table():
    """Backward-compatible alias used by earlier EDA versions."""
    return feature_group_table()
