# Early Sepsis Prediction from ICU Time-Series

> A literature-informed, missingness-aware temporal deep-learning framework for predicting a future positive `SepsisLabel` from ICU time-series data.

## Project Goal

Using the **PhysioNet/Computing in Cardiology Challenge 2019** public dataset, this project uses the previous **12 hours** of ICU measurements to predict whether `SepsisLabel` becomes positive within the **next 6 hours**.

The project focuses on:

- temporal physiological changes
- informative missingness
- measurement recency
- local and longer-range temporal dependencies
- multi-system physiological representation
- uncertainty and probability calibration
- model interpretability
- reproducible model release and inference

---

## Dataset

**PhysioNet/Computing in Cardiology Challenge 2019**

| Item | Data |
|---|---:|
| Patients | 40,336 |
| Public hospital systems | 2 |
| Site A | 20,336 patients |
| Site B | 20,000 patients |
| Predictor/context variables | 40 |
| Sampling | Hourly |
| Target | `SepsisLabel` |

The dataset contains vital signs, laboratory measurements, demographics, ICU context variables, and substantial missing data.

**Dataset reference:** Reyna et al. [1]

---

## Final Workflow

```text
Raw PhysioNet .psv files
        ↓
EDA + integrity checks
        ↓
Patient-level train / validation / test split
        ↓
Training-only preprocessing
        ↓
12-hour temporal windows
        ↓
Values + Observation Mask + Δtime
        ↓
Baseline comparison
LR / XGBoost / LSTM / TCN / Transformer
        ↓
Proposed framework
TCN + Transformer + missingness awareness
+ physiological grouping
        ↓
4-variant ablation study
        ↓
Held-out test evaluation
+ patient-level bootstrap confidence intervals
        ↓
Calibration + conformal uncertainty
        ↓
Integrated Gradients interpretability
        ↓
Freeze selected Full Proposed architecture
        ↓
Final refit on all 40,336 patients
        ↓
Export reproducible final_pipeline.pt
        ↓
Raw-data inference through src/inference.py
```

---

## 1. Exploratory Data Analysis

Notebook: `notebooks/01_EDA.ipynb`

Main steps:

- dataset integrity and schema checks
- full-cohort patient characteristics
- patient-level and hour-level class imbalance
- ICU record-length analysis
- feature missingness
- missingness by eventual sepsis status
- measurement frequency by eventual sepsis status
- selected feature distributions
- temporal trajectories around the first positive label
- Site A vs Site B descriptive comparison
- physiological/contextual feature grouping
- patient-level train/validation/test split
- leakage checks

The cohort calculations use **all 40,336 public patients**. Sampling is used only for visualization where loading every observation would add little value.

---

## 2. Temporal Representation and Preprocessing

For each dynamic variable, the model receives three channels:

```text
Value
+
Observation Mask
+
log(1 + Δtime)
```

where:

- **Value** = median-imputed and standardized physiological measurement
- **Mask** = whether the variable was actually measured at that hour
- **Δtime** = time since the variable was last measured

All preprocessing statistics for the development experiment are fitted on **training patients only**.

Static/context features:

```text
Age
Gender
Unit1
Unit2
HospAdmTime
```

Each temporal sample uses:

```text
12-hour observation window
        ↓
predict positive SepsisLabel
within the next 6 hours
```

---

## 3. Baseline and Temporal Model Comparison

Notebook: `notebooks/02_baselines_and_temporal_models.ipynb`

Models:

- Logistic Regression
- XGBoost
- LSTM
- Temporal Convolutional Network (TCN)
- Transformer

All reported confidence intervals use **patient-level bootstrap resampling**, so windows belonging to the same patient remain clustered.

### Held-out test results

| Model | AUROC | AUPRC | MCC | Balanced Accuracy | Sensitivity |
|---|---|---|---|---|---|
| Logistic Regression | 0.72 [0.69–0.74] | 0.05 [0.04–0.06] | 0.10 [0.08–0.12] | 0.62 [0.59–0.64] | 0.36 [0.32–0.41] |
| XGBoost | 0.75 [0.73–0.77] | 0.06 [0.05–0.08] | 0.11 [0.09–0.13] | 0.64 [0.62–0.66] | 0.42 [0.38–0.47] |
| LSTM | 0.78 [0.76–0.80] | 0.07 [0.06–0.09] | 0.15 [0.13–0.17] | 0.67 [0.65–0.70] | 0.48 [0.42–0.52] |
| TCN | 0.78 [0.76–0.80] | 0.08 [0.07–0.09] | 0.15 [0.13–0.17] | 0.69 [0.67–0.72] | 0.54 [0.49–0.59] |
| Transformer | **0.79 [0.77–0.81]** | 0.08 [0.07–0.09] | 0.15 [0.13–0.18] | 0.65 [0.63–0.68] | 0.40 [0.35–0.45] |

Random AUPRC reference on the test windows: approximately **0.021**.

Notebook 2 also produces:

- one violin plot per metric across all models
- a combined confusion-matrix figure for all models

### Fast Run

Notebook 2 includes a `FAST_RUN` mode for debugging data flow, model dimensions, training loops, and evaluation code. Final reported results use the full run.

---

## 4. Proposed Framework

Notebook: `notebooks/03_proposed_model.ipynb`

The project does **not** claim that TCNs, Transformers, missingness masks, or attribution methods are individually new. The contribution is their integration into one framework and the systematic evaluation of the components on the same cohort.

### Architecture

```text
12-hour ICU sequence
        │
        ├── standardized values
        ├── observation mask
        └── log(1 + Δtime)
        │
        ▼
Physiological-group embeddings
        │
        ▼
TCN
(local temporal patterns)
        │
        ▼
Transformer
(longer-range dependencies)
        │
        ▼
Temporal representation
        +
Static/context features
        │
        ▼
Binary sepsis-risk logit
```

Physiological groups include cardiovascular, respiratory, renal, hepatic, hematologic/coagulation, metabolic/acid-base, and general physiology.

---

## 5. Ablation Study

The final ablation compares exactly four architectures:

| Variant | TCN | Transformer | Mask | Δtime | Physiological groups |
|---|:---:|:---:|:---:|:---:|:---:|
| Transformer + Mask + Δtime | No | Yes | Yes | Yes | No |
| TCN + Transformer | Yes | Yes | No | No | No |
| TCN + Transformer + Mask + Δtime | Yes | Yes | Yes | Yes | No |
| **Full Proposed** | Yes | Yes | Yes | Yes | Yes |

### Held-out test results

| Variant | AUROC | AUPRC | MCC | Balanced Accuracy | Sensitivity |
|---|---|---|---|---|---|
| Transformer + Mask + Δtime | 0.78 [0.75–0.80] | 0.08 [0.06–0.09] | 0.15 [0.13–0.17] | 0.66 [0.63–0.68] | 0.42 [0.36–0.47] |
| TCN + Transformer | 0.67 [0.64–0.69] | 0.04 [0.03–0.05] | 0.08 [0.06–0.09] | 0.61 [0.59–0.63] | 0.47 [0.42–0.51] |
| TCN + Transformer + Mask + Δtime | 0.79 [0.77–0.81] | 0.08 [0.07–0.09] | 0.16 [0.14–0.18] | 0.67 [0.65–0.70] | 0.44 [0.39–0.50] |
| **Full Proposed** | **0.79 [0.77–0.81]** | **0.08 [0.07–0.10]** | **0.17 [0.15–0.19]** | **0.69 [0.66–0.71]** | **0.48 [0.43–0.53]** |

### Main ablation finding

The hybrid TCN + Transformer without explicit missingness information performed substantially worse. Adding **Mask + Δtime** increased AUROC from **0.67 to 0.79** and AUPRC from **0.04 to 0.08**.

Physiological grouping produced a smaller improvement, mainly in MCC, balanced accuracy, and sensitivity rather than AUROC.

Notebook 3 also produces metric-wise violin plots and a combined confusion-matrix comparison across the four variants.

---

## 6. Calibration, Uncertainty and Interpretability

Notebook: `notebooks/04_uncertainty_and_interpretability.ipynb`

### Probability calibration

The evaluated Full Proposed checkpoint showed poor raw probability calibration. Platt scaling fitted on validation predictions substantially improved test calibration:

| Probability | Brier | Log Loss | ECE |
|---|---:|---:|---:|
| Raw | 0.1121 | 0.3750 | 0.2406 |
| Platt calibrated | **0.0203** | **0.0917** | **0.0026** |

### Conformal uncertainty

A global binary conformal analysis reached approximately **90.6% coverage** at `alpha = 0.10`, but the prediction sets were dominated by the negative class:

- singleton rate: 0.919
- empty-set rate: 0.081
- ambiguous-set rate: 0
- observed prediction sets: `{0}` or empty

This is reported as a **limitation**, not as a clinically useful positive-class uncertainty result. Class-conditional/Mondrian conformal prediction is a natural future extension.

### Integrated Gradients

Integrated Gradients is used to inspect model behavior across temporal features, channel types, physiological groups, and static/context features.

Top temporal features included:

- Resp
- Calcium
- SBP
- BUN
- Phosphate
- FiO2
- Temp
- PTT
- Creatinine
- Lactate

Relative temporal-channel attribution:

| Channel | Relative attribution |
|---|---:|
| Value | 26.0% |
| Mask | 14.9% |
| **Δtime** | **59.1%** |

This complements the ablation result: measurement availability and especially **measurement recency** carry substantial predictive information in this model.

Attribution is interpreted as **model behavior**, not causal biological evidence.

---

## 7. Final Model Selection and Release Refit

The reported metrics above come from the original held-out development experiment.

After model selection was complete, the **Full Proposed** architecture and hyperparameters were frozen. A separate release model was then trained from scratch on **all 40,336 patients**:

```text
train + validation + test patients
        ↓
refit preprocessing statistics
on the complete cohort
        ↓
rebuild training windows
        ↓
Full Proposed model
trained for fixed 5 epochs
        ↓
export final_pipeline.pt
```

This all-data refit is **not used to estimate performance**. It is the model intended for future inference.

The previously selected validation threshold is retained and is not retuned on the full dataset.

---

## 8. Reproducible Inference Pipeline

The final release bundle stores:

- final all-data model weights
- exact dynamic feature order
- exact static/context feature order
- fitted preprocessing medians
- fitted means and standard deviations
- physiological group definitions
- model hyperparameters
- 12-hour window size
- 6-hour prediction horizon
- fixed decision threshold
- random seed and release metadata

Generated release folder:

```text
models/final_pipeline/
├── final_pipeline.pt
├── preprocessing_stats.json
├── config_proposed.yaml
├── patient_splits.csv
└── requirements_snapshot.txt
```

The patient split is retained so the original reported held-out experiment can be reconstructed.

### Run the released model

After obtaining the original PhysioNet `.psv` files:

```bash
python -m src.inference \
    --pipeline models/final_pipeline/final_pipeline.pt \
    --data-dir data/raw \
    --output results/predictions/final_pipeline_predictions.csv
```

For labelled evaluation-format files:

```bash
python -m src.inference \
    --pipeline models/final_pipeline/final_pipeline.pt \
    --data-dir data/raw \
    --output results/predictions/final_pipeline_evaluation.csv \
    --evaluation-mode
```

The inference path automatically applies the same feature ordering, fitted preprocessing, mask construction, `Δtime` transformation, temporal window construction, physiological architecture, and final trained model.

---

## 9. Evaluation Metrics

The project reports:

- AUROC
- AUPRC
- MCC
- Balanced Accuracy
- Sensitivity
- Specificity
- Precision
- F1

Metric uncertainty is reported using **95% patient-level bootstrap confidence intervals**:

```text
estimate [lower–upper]
```

Patients, rather than individual hourly windows, are resampled during bootstrapping to preserve within-patient dependence.

---

## 10. Literature-Informed Design

| Component | Literature context |
|---|---|
| Temporal ICU modelling | Reyna et al. [1] |
| TCN | Kok et al. [2] |
| Transformer | Wang et al. [3] |
| Hybrid convolution + attention | Wang et al. [3]; related hybrid work [4] |
| Interpretable sepsis ML | [5,6] |
| Conformal uncertainty | Xu et al. [7] |
| Missingness-aware representation | Motivated by clinical time-series modelling and directly tested by ablation in this project |

The project-level contribution is the **combined framework and controlled component evaluation**, rather than a claim that the individual methods are novel.

---

## 11. Project Structure

```text
sepsis_prediction/
│
├── README.md
├── config.yaml
├── config_proposed.yaml
├── config_interpretability.yaml
│
├── data/
│   ├── raw/
│   │   ├── training_setA/
│   │   └── training_setB/
│   ├── processed/
│   └── splits/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_baselines_and_temporal_models.ipynb
│   ├── 03_proposed_model.ipynb
│   └── 04_uncertainty_and_interpretability.ipynb
│
├── src/
│   ├── data_utils.py
│   ├── feature_utils.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   ├── interpretability.py
│   ├── release_pipeline.py
│   └── inference.py
│
├── models/
│   ├── checkpoints/
│   └── final_pipeline/
│
└── results/
    ├── metrics/
    ├── predictions/
    └── figures/
```

The raw PhysioNet data are not redistributed with this repository.

---

## 12. Current Status

- [x] Full-cohort EDA
- [x] Patient-level development split
- [x] Classical ML baselines
- [x] Temporal DL baselines
- [x] Proposed TCN-Transformer framework
- [x] Four-variant ablation study
- [x] Patient-level bootstrap confidence intervals
- [x] Model-comparison violin plots
- [x] Confusion-matrix comparisons
- [x] Probability calibration
- [x] Conformal uncertainty analysis
- [x] Integrated Gradients interpretability
- [x] Final full-cohort model refit
- [x] Reproducible model export
- [x] Raw-data inference utility

### Future work

- [ ] External or cross-site validation
- [ ] Class-conditional/Mondrian conformal prediction
- [ ] PhysioNet clinical Utility Score
- [ ] Dedicated multi-horizon early-warning analysis

---

## Main Research Question

> **Can a missingness-aware, physiologically structured temporal model improve early sepsis-label prediction while remaining interpretable and uncertainty-aware?**

---

## References

**[1] Reyna MA, Josef CS, Jeter R, et al.**  
*Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.*  
Critical Care Medicine. 2020;48(2):210–217.  
https://doi.org/10.1097/CCM.0000000000004145

**[2] Kok C, Jahmunah V, Oh SL, et al.**  
*Automated prediction of sepsis using temporal convolutional network.*  
Computers in Biology and Medicine. 2020.  
https://doi.org/10.1016/j.compbiomed.2020.103957

**[3] Wang et al.**  
*A time series driven model for early sepsis prediction based on transformer module.*  
BMC Medical Research Methodology. 2024;24:23.  
https://doi.org/10.1186/s12874-023-02138-6

**[4]**  
*An Interpretable and Uncertainty-Aware Deep Learning Framework for Early Sepsis Prediction Using SHAP-Enhanced Attention and Continuous-Time Neural Networks.*  
Machine Learning and Knowledge Extraction. 2026;8(5):129.  
https://www.mdpi.com/2504-4990/8/5/129

**[5] Li et al.**  
*Interpretable Machine Learning for Early Prediction of Prognosis in Sepsis: A Discovery and Validation Study.*  
Infectious Diseases and Therapy. 2022.  
https://doi.org/10.1007/s40121-022-00628-6

**[6]**  
*Development and validation of an interpretable machine learning for mortality prediction in patients with sepsis.*  
Frontiers in Artificial Intelligence. 2024;7:1348907.  
https://doi.org/10.3389/frai.2024.1348907

**[7] Xu et al.**  
*Development and Validation of an Interpretable Conformal Predictor to Predict Sepsis Mortality Risk: Retrospective Cohort Study.*  
Journal of Medical Internet Research. 2024;26:e50369.  
https://doi.org/10.2196/50369
