# Team Contributions

**Project:** Real Estate Segmentation (Melbourne housing), unsupervised clustering
**Course:** Machine Learning, Helwan National University, Faculty of Computers and Information Technology, Fall 2026/2027
**Repository:** https://github.com/nadaelgamilyy/Real-Estate-
**Dataset:** Melbourne housing snapshot (about 13,500 real property sales, 21 raw columns)

> Fill in every `[TODO]` before submission. Names, IDs, commit counts and pull request links must come from the real GitHub history (`git shortlog -sn` and the Pull requests tab).

---

## 1. Team overview

| # | Name | ID | Role | Main deliverables |
|---|------|----|------|-------------------|
| 1 | [hana mohamed ] | [931260158] | Dataset, EDA and GUI (bonus +2) | EDA notebook, Streamlit app |
| 2 | [nour ayman mohamed] | [931260068] | Data cleaning and cluster profiling | Cleaning notebook, cleaned dataset, cleaning decisions, cluster profiling |
| 3 | [haidy hesham mohamed] | [931240395] | Feature engineering and scaling | Feature notebook, scaled feature matrix, saved encoder and scaler |
| 4 | [youmna ahmed elsayed] | [931240410] | K-Means | K-Means notebook, shared metric and tuning helpers |
| 5 | [nada ahmed elgamily] | [931240389] | DBSCAN and PCA K-Means (bonus) | DBSCAN notebook, PCA K-Means notebook |
| 6 | [asmaa ramadan ali] | [931240035] | Agglomerative clustering, repository and paperwork | Agglomerative notebook, README, cover sheet |
| 7 | [naja hossam eldin] | [931240386] | Gaussian Mixture Model, final comparison and final model | GMM notebook, comparison table, final model |

---

## 2. How the work fits together

Each member's output is the next member's input:

1. **Member 1** explored the raw data and produced a list of problems to fix.
2. **Member 2** cleaned the data using that list and exported the cleaned dataset.
3. **Member 3** encoded, engineered and scaled the cleaned data into the feature matrix (19 numeric features) and a 2D PCA projection used only for plotting.
4. **Members 4, 5, 6 and 7** each ran one clustering algorithm on the same feature matrix, tuned it with GridSearchCV and evaluated it with the same three metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz).
5. **Member 7** merged all results into one comparison table and justified the final model.
6. **Member 2** profiled and named the final clusters, and **Member 1** connected the final model to the app.

---

## 3. Individual contributions

### Member 1: Dataset, EDA and GUI

**Name / ID:** [TODO]

**Responsibilities**
- Chose and justified the dataset (large, real-world, messy).
- Loaded and inspected the data, analysed distributions and correlations, and produced the initial visualisations.
- Listed the data problems for the cleaning step.
- Built the Streamlit app that takes a property's features and shows its predicted segment (bonus +2).

**Deliverables:** `[TODO: EDA notebook filename]`, `[TODO: app path]`

**Evidence:** commits [TODO], pull requests [TODO]

---

### Member 2: Data cleaning and cluster profiling

**Name / ID:** [TODO]

**Responsibilities**
- Handled missing values (for example `BuildingArea`, about half missing, was filled group by group instead of with a single constant, and a missing-value flag was added), removed duplicate records and handled outliers.
- Fixed inconsistent values and data types and documented each decision with its reason.
- Explained why class imbalance does not apply (clustering has no labels).
- Profiled and named the final clusters in original units.

**Deliverables:** `[TODO: cleaning notebook]`, cleaned dataset, `[TODO: cleaning decisions file]`, `[TODO: profiling notebook]`

**Evidence:** commits [TODO], pull requests [TODO]

---

### Member 3: Feature engineering and scaling

**Name / ID:** [TODO]

**Responsibilities**
- Encoded categorical variables (property type and region).
- Created features such as price per square metre and bathrooms per room.
- Selected features and standardised the numeric ones, producing the final 19-feature matrix.
- Produced the 2D PCA embedding used by all members for plotting.
- Saved the fitted encoder and scaler so the app can transform new input in the same way.

**Deliverables:** `[TODO: feature notebook]`, `features_scaled.csv`, `features_2d_pca.csv`, `features_unscaled.csv`, saved encoder and scaler

**Evidence:** commits [TODO], pull requests [TODO]

---

### Member 4: K-Means

**Name / ID:** [TODO]

**Responsibilities**
- Implemented K-Means, tested a range of K values and applied the Elbow Method.
- Calculated Silhouette, Davies-Bouldin and Calinski-Harabasz scores and visualised the clusters.
- Tuned the parameters with GridSearchCV, using a clustering-friendly adaptation.
- Provided the shared helpers for metrics and tuning that other members reused.

**Key result:** K-Means gave the best Silhouette (about 0.168) and Calinski-Harabasz (about 2,940) in the team comparison, with K = 2. `[TODO: confirm against the final comparison table]`

**Deliverables:** `[TODO: K-Means notebook]`, `[TODO: helper files]`, `[TODO: results files]`

**Evidence:** commits [TODO], pull requests [TODO]

---

### Member 5: DBSCAN and PCA K-Means (bonus)

**Name / ID:** [TODO]

**DBSCAN responsibilities**
- Verified the input data and used the scaled 19-feature matrix for fitting, with the PCA projection only for plotting.
- Built the k-distance plot (no sharp knee, which showed the data has a continuous density) and ran a grid over `eps` and `min_samples`.
- Identified core, border and noise points.
- Evaluated with Silhouette, Davies-Bouldin and Calinski-Harabasz, both excluding noise and counting noise as its own cluster, and reported per-cluster silhouette.
- Tuned with GridSearchCV using a custom scorer: single split, silhouette on non-noise points, and constraints (at least 2 clusters, at most 30% noise, largest cluster at most 60%). Without constraints, a plain silhouette scorer would select settings with over 90% noise.
- Compared Euclidean and Manhattan distance.
- Profiled the clusters in original units.

**DBSCAN key results**
- Best setting: `eps = 1.8`, `min_samples = 20`, Euclidean.
- 4 clusters, 9.4% noise, largest cluster 48.6% of the data.
- Silhouette 0.138, Davies-Bouldin 1.81, Calinski-Harabasz about 1,484.
- Only `eps ≤ 1.8` was usable; at `eps = 1.9` everything merged into one cluster.
- Limitation: DBSCAN cannot assign new points to clusters without a helper model.

**PCA K-Means (bonus: modified version of the best model)**
- Ran K-Means on the first 6 PCA components (81% of the variance) instead of the full 19 features, after choosing the component count from the explained-variance curve.
- Compared it with plain K-Means for K = 2 to 10, with all metrics calculated on the same original feature matrix, and tuned it with GridSearchCV over the number of components and K (with 19 components as the plain K-Means control).
- Result at K = 4: Silhouette improved from 0.1476 to 0.1599 (about +8%), and the improvement held in 10 of 10 random seeds. Davies-Bouldin (1.841 to 1.857) and Calinski-Harabasz (2,296 to 2,286) were essentially unchanged.
- Limits: no meaningful gain at other values of K, and with 10 components (95% of the variance) it behaves like plain K-Means. The K = 4 result is not compared directly with the K = 2 winner in the table, since it solves a finer segmentation problem.
- Produced four interpretable segments: mid-priced suburban houses, small inner-city units, premium large houses and larger outer-suburb family homes.

**Deliverables:** DBSCAN notebook `[TODO: filename]`, `Notebooks/09_pca_kmeans.ipynb`, `results/metrics_pca_kmeans.csv`, `results/labels_pca_kmeans.csv`, `results/pca_kmeans_vs_kmeans.csv`, `results/pca_kmeans_cluster_profile.csv`, figures `results/figures/pca_kmeans_*.png`, `[TODO: DBSCAN results files]`

**Evidence:** commits [TODO], pull requests [TODO]

---

### Member 6: Agglomerative clustering, repository and paperwork

**Name / ID:** [TODO]

**Responsibilities**
- Implemented Agglomerative clustering, compared linkage methods and numbers of clusters, and built a dendrogram.
- Calculated the three clustering metrics and tuned the parameters with GridSearchCV.
- Set up the repository, README and requirements file, and handled the cover sheet and the dataset message to the TA.

**Key result:** Agglomerative clustering had the best Davies-Bouldin index (about 1.66) in the comparison. `[TODO: confirm against the final comparison table]`

**Deliverables:** `[TODO: Agglomerative notebook]`, `README.md`, `requirements.txt`, filled cover sheet

**Evidence:** commits [TODO], pull requests [TODO]

---

### Member 7: Gaussian Mixture Model, final comparison and final model

**Name / ID:** [TODO]

**Responsibilities**
- Implemented the Gaussian Mixture Model, tested numbers of components and covariance types, and analysed cluster membership probabilities.
- Tuned with GridSearchCV and calculated the three clustering metrics.
- Built the final comparison table of all algorithms (including the bonus rows) and wrote the justification for the best model.
- Saved the final model for the app.

**Key result:** GMM scored close behind K-Means (Silhouette about 0.161). `[TODO: confirm against the final comparison table]`

**Deliverables:** `[TODO: GMM notebook]`, `[TODO: comparison table]`, `[TODO: final model files]`

**Evidence:** commits [TODO], pull requests [TODO]

---

### Bonus: HDBSCAN (newer version of DBSCAN)

**Owner:** [TODO]

HDBSCAN is the hierarchical, density-based upgrade of DBSCAN. It handles clusters of different densities and does not need a single `eps`. It is included as a bonus row in the comparison table.

**Deliverables:** `[TODO: notebook and results files]`

---

## 4. Shared practices

- All work is in this GitHub repository, with commits from every member.
- Each member owns their own notebook, which avoids merge conflicts.
- Every algorithm used the same feature matrix and the same three metrics, so the comparison is fair.
- `random_state = 42` is used in all models and sampling.
- Cleaning and modelling decisions are documented in the notebooks and in the project documentation.

## 5. Known limitations (for the discussion)

- The winning K-Means model uses K = 2, a coarse split into smaller-and-cheaper versus larger-and-pricier properties.
- `price_per_sqm` is derived from `Price`, so price is partly counted twice in the feature matrix.
- Internal clustering metrics are low overall (Silhouette below 0.17 for every model), so the data forms a continuous spread of properties rather than clearly separated groups.
- DBSCAN and Agglomerative cannot predict new points directly, which matters if either is used in the app.
