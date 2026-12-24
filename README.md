# Unsupervised Learning Lab

A small, reproducible customer-segmentation project for learning how to prepare data, fit clustering models, and inspect their results.
Use Python 3.10 or newer.

## What is included

- `data/customers.csv` — synthetic customer behavior data; it contains no real personal information.
- `src/train_models.py` — scales the selected features, fits four clustering algorithms, computes a two-component PCA view, and writes visualization-ready results.
- `outputs/model_results.json` — generated model results, consumed by the HTML dashboard.
- `index.html` — interactive model comparison, PCA scatter plot, metrics, and learner tasks.

The four clustering models are K-Means, DBSCAN, HDBSCAN, and agglomerative (hierarchical) clustering. PCA is also fit, but it is a dimensionality-reduction method—not a clustering model. It gives the dashboard a shared 2D view of the five-dimensional customer data.

The `reference_profile` column is included only so you can evaluate the synthetic example with Adjusted Rand Index (ARI). The training script does not use it to scale features or fit any model.

## Run the project

From this folder, create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

Fit the models and generate the dashboard data:

```bash
python src/train_models.py
```

Serve the folder locally so the browser can load the generated JSON:

```bash
python -m http.server 8000
```

Open `http://localhost:8000` and choose **Open dashboard**. The project does not send its data anywhere.

## Try your own data

Replace `data/customers.csv` with a CSV containing at least two numeric feature columns. By default, the script expects the five feature columns listed in `DEFAULT_FEATURES`; pass different column names with `--features`. Use `--id-column` to select an identifier column and `--reference-column` if you have a reference label for evaluation only.

Examples:

```bash
python src/train_models.py --k 4 --dbscan-eps 1.2 --hdbscan-min-cluster-size 8
python src/train_models.py --features age annual_spend visit_count --id-column customer_id
```

After training again, refresh the dashboard. Interpret the metric values in context: silhouette may be undefined for a one-cluster/noise result, and a high ARI is available only when reference labels exist.
