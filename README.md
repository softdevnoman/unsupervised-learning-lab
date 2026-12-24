# Unsupervised Learning Lab

A reproducible customer-segmentation project for learning how to prepare unlabelled data, fit clustering models, compare their assumptions, and inspect the results through an interactive dashboard.

The project compares four clustering algorithms:

- **K-Means**
- **DBSCAN**
- **HDBSCAN**
- **Agglomerative (hierarchical) clustering**

It also fits **Principal Component Analysis (PCA)**. PCA is a dimensionality-reduction method, not a clustering model. In this project, PCA converts the five customer features into a shared two-dimensional view so the dashboard can plot every model's clusters on the same map.

Use Python 3.10 or newer.

## Dataset

`data/customers.csv` contains **48 synthetic customer records** and no real personal information.

| Column | Purpose |
| --- | --- |
| `customer_id` | Customer identifier |
| `monthly_visits` | Number of visits per month |
| `spending_score` | Relative spending level |
| `avg_basket_usd` | Average basket value in US dollars |
| `promo_response_pct` | Percentage response to promotions |
| `days_since_visit` | Days since the customer's last visit |
| `reference_profile` | Synthetic reference group used only for evaluation |

The five numeric behaviour columns are used as model features. They are standardized with `StandardScaler` before clustering so a feature measured in dollars does not dominate a feature measured as a small count.

The reference profiles are:

- `regular_value` — 15 customers
- `loyal_high_value` — 15 customers
- `occasional_premium` — 15 customers
- `rare_pattern` — 3 customers

`reference_profile` is **not** used to scale features or fit any model. It is used only after clustering to calculate Adjusted Rand Index (ARI), which shows how closely each unsupervised result matches the synthetic reference groups.

## Default model settings

| Model | Default parameters |
| --- | --- |
| K-Means | `n_clusters=3`, `n_init=20`, `random_state=42` |
| DBSCAN | `eps=1.35`, `min_samples=4` |
| HDBSCAN | `min_cluster_size=6`, `min_samples=4` |
| Hierarchical | `n_clusters=3`, `linkage="ward"` |
| PCA | `n_components=2`, `random_state=42` |

The training script also calculates K-Means inertia for K values from 1 to 8, allowing the dashboard to display an elbow diagnostic.

## Results on the included dataset

| Model | Clusters | Noise points | Silhouette | Reference ARI | Cluster sizes |
| --- | ---: | ---: | ---: | ---: | --- |
| K-Means | 3 | 0 | 0.616 | 0.901 | 15, 17, 16 |
| DBSCAN | 3 | 3 | **0.711** | **1.000** | 15, 15, 15 |
| HDBSCAN | 3 | 3 | **0.711** | **1.000** | 15, 15, 15 |
| Hierarchical | 3 | 0 | 0.616 | 0.901 | 17, 16, 15 |

DBSCAN and HDBSCAN recover the three main synthetic profiles exactly and label the three `rare_pattern` customers as noise. K-Means and hierarchical clustering must assign every customer to one of the three requested clusters, so the rare-pattern customers are absorbed into the main groups.

Silhouette is calculated only for customers assigned to a cluster; noise points are excluded. That is one reason density-based models can show a higher silhouette score when they leave difficult points unassigned.

PCA retains **77.86%** of the total variance in two components:

- PC1: **50.21%**
- PC2: **27.65%**

The remaining variance is not visible in the dashboard's 2D plot, so points that appear close in the PCA view may still differ in the original five-dimensional feature space.

## Interactive dashboard

`index.html` is an interactive dashboard that loads `outputs/model_results.json`. It includes:

- A shared PCA scatter plot coloured by each model's output
- Model comparison metrics
- K-Means centres and elbow diagnostic
- DBSCAN core, border, and noise point information
- HDBSCAN membership probabilities
- Hierarchical merge-tree information
- PCA explained variance and feature loadings
- Explanations of each model's assumptions
- Learner tasks and project-extension ideas

Separate interactive tutorials are included in `visualizations/`:

- `kmeans_visualization.html`
- `pca_visualization.html`
- `hierarchical_clustering.html`
- `dbscan_visualization.html`
- `hdbscan_visualization.html`

## Project structure

```text
unsupervised-learning-lab/
├── data/
│   └── customers.csv
├── outputs/
│   └── model_results.json
├── src/
│   └── train_models.py
├── visualizations/
│   ├── dbscan_visualization.html
│   ├── hdbscan_visualization.html
│   ├── hierarchical_clustering.html
│   ├── kmeans_visualization.html
│   └── pca_visualization.html
├── .gitignore
├── index.html
├── README.md
└── requirements.txt
```

## Run the project

From this folder, create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

Fit the models and regenerate the dashboard data:

```bash
python src/train_models.py
```

Serve the folder locally so the browser can load the generated JSON:

```bash
python -m http.server 8000
```

Open `http://localhost:8000` and choose **Open dashboard**. The project does not send its data anywhere.

## Try your own data

Replace `data/customers.csv` with a CSV containing at least two numeric feature columns. By default, the script expects the five feature columns listed above. Pass different column names with `--features`. Use `--id-column` to select an identifier column and `--reference-column` if you have a reference label for evaluation only.

Examples:

```bash
python src/train_models.py --k 4 --dbscan-eps 1.2 --hdbscan-min-cluster-size 8
python src/train_models.py --features age annual_spend visit_count --id-column customer_id
```

Other useful options include:

```bash
python src/train_models.py --help
```

After training again, refresh the dashboard. Interpret the metric values in context: silhouette may be undefined for a one-cluster/noise result, and ARI is available only when reference labels exist.

## How to interpret the models

- **K-Means** works well when clusters are compact and roughly spherical, but the number of clusters must be chosen in advance and every point is assigned to a cluster.
- **DBSCAN** finds dense regions and can identify noise, but its result is sensitive to `eps`, `min_samples`, feature scaling, and varying cluster density.
- **HDBSCAN** extends density-based clustering across multiple density levels and provides membership probabilities, but its parameters still affect which groups are considered stable.
- **Hierarchical clustering** shows how points and groups merge step by step, but the final number of clusters still requires a cut or a chosen cluster count.
- **PCA** helps visualize and compress data, but principal components are mathematical combinations of features and may be harder to interpret than the original measurements.

## Limitations

- The included dataset is small and synthetic, with clearly separated groups. Real customer data is usually noisier, larger, and less cleanly clustered.
- Results depend strongly on feature selection and scaling.
- K-Means and hierarchical clustering do not identify noise points in this configuration.
- DBSCAN and HDBSCAN may label valid but unusual customers as noise; noise does not automatically mean bad data.
- Silhouette and ARI measure different things. ARI is available here only because synthetic reference profiles were created for evaluation.
- The dashboard is a local static project. It does not provide user accounts, database storage, scheduled retraining, or a production API.
- Future improvements could include larger real-world datasets, categorical-feature handling, parameter-search tools, cluster profiling, stability testing across samples, and exportable customer-segment reports.
