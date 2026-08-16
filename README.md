# Rain Tomorrow — Logistic Regression

## Purpose
Predicts whether it will rain tomorrow at an Australian weather station, using the previous
day's weather observations. The model is trained on a Kaggle historical weather dataset and
then validated on an independent dataset from Australia's Bureau of Meteorology (BOM) to
check whether it generalizes beyond its training source.

## Technical Stack
- **Python 3.12**, managed with [uv](https://docs.astral.sh/uv/)
- **PyTorch** — logistic regression implemented as a single-layer `nn.Linear` model with
  `BCEWithLogitsLoss`
- **scikit-learn** — evaluation metrics (recall, precision, ROC-AUC, confusion matrix)
- **pandas / numpy** — data cleaning, feature engineering
- **matplotlib / seaborn** — visualizations, including feature coverage and distribution
  analysis during exploration
- **TensorBoard** — training/test loss tracking
- **Jupyter** — exploration and modeling notebooks (early exploration was prototyped on
  Google Colab before moving to a local `uv`-managed environment)

## Data Cleaning & Exploration
See [`data_cleaning_and_analysis.ipynb`](data_cleaning_and_analysis.ipynb). Before modeling,
the raw Kaggle, BOM, and SILO extracts were explored to understand coverage and shape:
- Parsed and typed the `DATE` column and coerced all weather fields to numeric, filtering
  the usable date range.
- Corrected records where `MAX_T_C` and `MIN_T_C` were swapped by reassigning the higher
  and lower values.
- Checked null counts per column — `SUN_HRS` was missing in ~39% of rows and was dropped as
  a feature.
- Visualized feature coverage by location and month as a heatmap to spot gaps in the time
  series across stations.
- Plotted raw feature distributions to check skew, which showed `RAIN_MM` was heavily
  right-skewed and needed a log transform before z-score normalization.
- Re-plotted distributions after `log1p` + z-score normalization to confirm the transform
  reduced skew.

<p align="center">
  <img src="assets/feature_coverage_heatmap.png" width="90%" />
</p>
<p align="center">
  <img src="assets/raw_feature_distributions.png" width="45%" />
  <img src="assets/normalized_feature_distributions.png" width="45%" />
</p>

## Approach
- Features: max/min temperature, rainfall (log-transformed), 9am/3pm humidity, cyclic
  (sin/cos) day-of-year encoding, and one-hot encoded station location.
- Split chronologically to avoid leakage: trained on 2009–2014, tuned threshold on
  2015–2016, validated on 2017.
- Class imbalance (~23% rain days) handled with a `pos_weight` term in the loss function.
- Classification threshold (0.52) chosen from the precision/recall tradeoff on the test set
  rather than the default 0.5, to favor recall (catching rain days) over raw accuracy.

## Results

| Dataset | Recall | Precision | ROC-AUC | Accuracy | Baseline Accuracy |
|---|---|---|---|---|---|
| 2017 Validation (Kaggle) | 0.711 | 0.464 | 0.820 | 76.4% | 78.7% |
| BOM (out-of-sample) | 0.555 | 0.542 | 0.790 | 77.4% | 75.3% |

The model beats the "always predict no rain" baseline on ROC-AUC in both cases, but trails
it on raw accuracy — expected, since the threshold was deliberately tuned to prioritize
recall.

<p align="center">
  <img src="assets/threshold_tuning.png" width="45%" />
  <img src="assets/validation_roc_curve.png" width="45%" />
</p>
<p align="center">
  <img src="assets/validation_confusion_matrix.png" width="45%" />
  <img src="assets/bom_confusion_matrix.png" width="45%" />
</p>

## What Was Learned
- **Accuracy is a misleading metric under class imbalance.** On BOM data the model scored
  higher accuracy than on its own validation set, yet recall dropped substantially — it was
  missing more actual rain days while looking "better" on paper.
- **Same-source validation overstates real-world performance.** Metrics dropped when moving
  from the Kaggle validation split to the independent BOM dataset, showing the model had
  partly fit source-specific patterns rather than pure weather signal.
- **Threshold selection is a modeling decision, not an afterthought.** Choosing the
  classification threshold based on the recall/precision tradeoff (rather than defaulting to
  0.5) meaningfully changed which errors the model makes.

## Setup
```bash
uv sync
uv run jupyter notebook Model1_Logistic_Regression.ipynb
```

## Data
CSV files in `input_data/` are pre-matched Kaggle and BOM weather records joined by
location, used directly by the notebook.
