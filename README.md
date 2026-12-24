# Real Estate Segmentation

Unsupervised segmentation of Melbourne property listings. We compare several clustering algorithms to group similar properties into market segments.

## Contents

- [Goal](#goal)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Features](#features)
- [Results](#results)
- [Segments](#segments)
- [Setup](#setup)
- [Requirements](#requirements)
- [Preprocessing new data](#preprocessing-new-data)
- [Project structure](#project-structure)
- [Known issues](#known-issues)

## Goal

Group Melbourne properties with similar characteristics, without any labels. The segments can help describe the market and compare listings of the same kind.

## Dataset

`Data/Raw/melb_data.csv` holds 13,580 listings with 21 columns. After cleaning, 13,528 rows remain (see [docs/cleaning_decisions.md](docs/cleaning_decisions.md)).

## Pipeline

| Notebook (in `Notebooks/`) | Step |
|---|---|
| `01_EDA` | Exploratory data analysis |
| `02datacleaning` | Cleaning, outliers and imputation (written for Google Colab) |
| `03_feature_engineering` | New features, encoding, scaling (19 features) and PCA |
| `04_kmean` | K-Means |
| `05_dbscan` | DBSCAN |
| `06_agglomerative_2` | Agglomerative clustering |
| `08_HDBSCAN(bonus)` | HDBSCAN (bonus) |
| `07_gmm_comparison` | Gaussian Mixture, model comparison and final model |
| `09_pca_kmeans` | K-Means on PCA components (bonus) |
| `10_cluster_profiling` | Segment profiles and names |

Run the model notebooks (04, 05, 06, 08 and 09) before 07, then run 10.

## Features

The model uses 19 features:

- **Numeric (12):** `Rooms`, `Price`, `Distance`, `Bathroom`, `Car`, `Landsize`, `BuildingArea`, `Lattitude`, `Longtitude`, `Propertycount`, `price_per_sqm`, `bath_per_room`.
- **Encoded (7):** two columns for `Type` and five for `Regionname`.

`Price` is log-transformed, `BuildingArea` uses `log1p` and `Landsize` uses a square root. The numeric features are then standardised. The three small Victoria regions are merged into `Other Victoria`.

## Evaluation metrics

| Metric | Meaning | Better |
|---|---|---|
| Silhouette | How close a point is to its own cluster compared with others (-1 to 1) | Higher |
| Davies-Bouldin | How similar each cluster is to its closest neighbour | Lower |
| Calinski-Harabasz | Spread between clusters compared with spread inside them | Higher |

## Results

Values from the comparison in notebook 07. Noise points are excluded from the metrics.

| Model | Clusters | Noise | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|---|---|
| **K-Means** | 2 | 0% | **0.168** | 2.039 | **2941** |
| GMM | 2 | 0% | 0.161 | 2.072 | 2840 |
| PCA K-Means (bonus) | 4 | 0% | 0.160 | 1.857 | 2286 |
| Agglomerative | 2 | 0% | 0.148 | **1.660** | 1762 |
| DBSCAN | 4 | 9.4% | 0.138 | 1.806 | 1484 |
| HDBSCAN (bonus) | 13 | 25.5% | 0.125 | 1.991 | 983 |

**Selected model: K-Means (k = 2).** It has the best Silhouette and Calinski-Harabasz scores, gives balanced segments and can assign new properties. Its mean Adjusted Rand Index over five 80% samples is 0.974, so the grouping is stable.

The low Silhouette values show that the segments overlap considerably. Treat them as broad market groups, not sharply separated classes.

## Segments

### Main model: K-Means (medians)

| | Compact homes and units | Larger family houses |
|---|---|---|
| Properties | 7,227 (53%) | 6,301 (47%) |
| Price | 700,000 | 1,280,000 |
| Rooms / bathrooms | 2 / 1 | 4 / 2 |
| Building area, recorded only (m²) | 97 | 175 |
| Land size (m²) | 228 | 605 |
| Distance to city centre (km) | 7.8 | 11.2 |
| Houses | 53% | 89% |

Price per m² is similar in both, so the split is mainly about size.

### Detailed view: PCA K-Means (4 segments)

This model runs K-Means on 6 principal components (81% of the variance).

| Segment | Share | Median price | Rooms | Distance (km) |
|---|---|---|---|---|
| Mid-priced suburban houses | 32% | 784,000 | 3 | 11.1 |
| Small inner-city units | 30% | 650,000 | 2 | 6.1 |
| Premium large houses | 23% | 1,750,000 | 4 | 8.0 |
| Larger outer-suburb family homes | 15% | 1,035,000 | 3 | 14.6 |

At k = 4 it raises the Silhouette from 0.148 (plain K-Means) to 0.160. The other two metrics are about the same.

## Setup

Requires Python 3.10 to 3.13.

```bash
git clone https://github.com/nadaelgamilyy/Real-Estate-.git
cd Real-Estate-
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Requirements

All packages are listed in [requirements.txt](requirements.txt) and installed with `pip install -r requirements.txt`.

| Package | Used for |
|---|---|
| scikit-learn | Clustering, scaling, encoding, PCA and metrics |
| numpy | Numerical operations |
| pandas | Loading and cleaning data |
| scipy | Dendrograms and distance calculations |
| joblib | Saving and loading fitted objects |
| matplotlib, seaborn | Plots |
| jupyterlab | Running the notebooks |

Versions are pinned so that everyone installs the same ones. Keep `scikit-learn` at 1.6.1, because the files in `models/` were saved with it.

## Running the notebooks

Open them from the `Notebooks/` folder in Jupyter. Run cleaning and feature engineering before the models, and notebook 08 before notebook 07. The processed data is already committed, so you can start from the modelling notebooks. Read [Known issues](#known-issues) first.

## Preprocessing new data

Run from the repository root:

```python
import pandas as pd
from src.preprocessing import transform_new_data

raw = pd.read_csv("Data/processed/cleaned_data (2).csv")
X = transform_new_data(raw.head())   # scaled, 19 columns
```

Required columns: `Type`, `Regionname`, `Rooms`, `Bathroom`, `Car`, `Price`, `Distance`, `Landsize`, `BuildingArea`, `Lattitude`, `Longtitude`, `Propertycount` (the spellings match the dataset). Missing values are not accepted.

## Project structure

```
Data/         raw and processed data
Notebooks/    analysis and modelling
src/          preprocessing, metrics and tuning helpers
models/       fitted scaler, encoder, PCA and parameters
results/      labels, metrics and figures
docs/         cleaning decisions
app/          placeholder (no application yet)
# Notebooks
- `02_data_cleaning.ipynb` - data cleaning (Member 2).
```

## Known issues

- Several notebooks use `data/` while the folder is `Data/`. This breaks on Linux.
- Notebooks 03 and 10 expect `cleaned_data.csv`, but the committed file is `cleaned_data (2).csv`.
- Notebook 08 imports helper functions that are not in `src/`.
- Notebook 07 expects the Agglomerative and HDBSCAN outputs in `results/`. The Agglomerative files are in `results/figures/` and the HDBSCAN files are not committed.
- Notebook 10 needs `results/final_labels.csv`, which notebook 07 creates and is not committed. The final model file is not committed either.
- The saved K-Means labels have 13,529 rows, one more than the current data.
