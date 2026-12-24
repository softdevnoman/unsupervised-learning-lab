#!/usr/bin/env python3
"""Fit four clustering models and PCA on the synthetic customer dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = [
    "monthly_visits",
    "spending_score",
    "avg_basket_usd",
    "promo_response_pct",
    "days_since_visit",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train K-Means, DBSCAN, HDBSCAN, and agglomerative clustering."
    )
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "customers.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "model_results.json",
    )
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--id-column", default="customer_id")
    parser.add_argument("--reference-column", default="reference_profile")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--dbscan-eps", type=float, default=1.35)
    parser.add_argument("--dbscan-min-samples", type=int, default=4)
    parser.add_argument("--hdbscan-min-cluster-size", type=int, default=6)
    parser.add_argument("--hdbscan-min-samples", type=int, default=4)
    parser.add_argument("--linkage", choices=("ward", "complete", "average", "single"), default="ward")
    return parser.parse_args()


def read_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, list[str], pd.Series | None]:
    frame = pd.read_csv(args.csv)
    missing = [column for column in args.features if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing feature column(s): {', '.join(missing)}")
    if len(args.features) < 2:
        raise ValueError("Choose at least two numeric features so PCA can draw a 2D map.")
    if len(frame) < 3:
        raise ValueError("The dataset needs at least three rows.")
    if frame[args.features].isna().any().any():
        raise ValueError("Feature columns contain missing values. Fill or remove them before training.")
    if not all(pd.api.types.is_numeric_dtype(frame[column]) for column in args.features):
        raise ValueError("Every selected feature must be numeric.")
    reference = frame[args.reference_column].copy() if args.reference_column in frame else None
    values = frame[args.features].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature columns contain infinite or non-finite values.")
    if not 1 <= args.k < len(frame):
        raise ValueError(f"K must be between 1 and {len(frame) - 1}.")
    return frame, values, args.features, reference


def score_model(
    labels: np.ndarray,
    scaled_values: np.ndarray,
    reference: pd.Series | None,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    noise_mask = labels != -1
    assigned_labels = labels[noise_mask]
    assigned_values = scaled_values[noise_mask]
    cluster_ids = sorted(int(value) for value in np.unique(labels) if value != -1)
    silhouette: float | None = None
    if len(cluster_ids) > 1 and len(assigned_labels) > len(cluster_ids):
        silhouette = float(silhouette_score(assigned_values, assigned_labels))
    ari: float | None = None
    if reference is not None:
        ari = float(adjusted_rand_score(reference.astype(str), labels))
    counts = {
        str(cluster): int(np.count_nonzero(labels == cluster))
        for cluster in cluster_ids
    }
    return {
        "cluster_count": len(cluster_ids),
        "noise_count": int(np.count_nonzero(labels == -1)),
        "silhouette": silhouette,
        "reference_ari": ari,
        "cluster_sizes": counts,
        "labels": labels.tolist(),
    }


def fit_models(
    scaled_values: np.ndarray,
    reference: pd.Series | None,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, float | int]]]:
    models: dict[str, dict[str, Any]] = {}

    kmeans = KMeans(n_clusters=args.k, n_init=20, random_state=42)
    kmeans_labels = kmeans.fit_predict(scaled_values)
    models["kmeans"] = {
        **score_model(kmeans_labels, scaled_values, reference),
        "inertia": float(kmeans.inertia_),
        "iterations": int(kmeans.n_iter_),
        "parameters": {"n_clusters": args.k, "n_init": 20, "random_state": 42},
        "centers_scaled": kmeans.cluster_centers_.tolist(),
    }

    dbscan = DBSCAN(eps=args.dbscan_eps, min_samples=args.dbscan_min_samples)
    dbscan_labels = dbscan.fit_predict(scaled_values)
    models["dbscan"] = {
        **score_model(dbscan_labels, scaled_values, reference),
        "parameters": {"eps": args.dbscan_eps, "min_samples": args.dbscan_min_samples},
        "core_indices": dbscan.core_sample_indices_.tolist(),
    }

    hdbscan = HDBSCAN(
        min_cluster_size=args.hdbscan_min_cluster_size,
        min_samples=args.hdbscan_min_samples,
    )
    hdbscan_labels = hdbscan.fit_predict(scaled_values)
    models["hdbscan"] = {
        **score_model(hdbscan_labels, scaled_values, reference),
        "parameters": {
            "min_cluster_size": args.hdbscan_min_cluster_size,
            "min_samples": args.hdbscan_min_samples,
        },
        "membership_probabilities": hdbscan.probabilities_.tolist(),
    }

    hierarchy = AgglomerativeClustering(
        n_clusters=args.k,
        linkage=args.linkage,
        compute_distances=True,
    )
    hierarchy_labels = hierarchy.fit_predict(scaled_values)
    models["hierarchical"] = {
        **score_model(hierarchy_labels, scaled_values, reference),
        "parameters": {"n_clusters": args.k, "linkage": args.linkage},
        "merge_tree": [
            {
                "left": int(children[0]),
                "right": int(children[1]),
                "distance": float(hierarchy.distances_[index]),
            }
            for index, children in enumerate(hierarchy.children_)
        ],
    }

    curve: list[dict[str, float | int]] = []
    for k in range(1, min(8, len(scaled_values) - 1) + 1):
        elbow_model = KMeans(n_clusters=k, n_init=10, random_state=100 + k)
        elbow_model.fit(scaled_values)
        curve.append({"k": k, "inertia": float(elbow_model.inertia_)})
    return models, curve


def main() -> None:
    args = parse_args()
    started = perf_counter()
    frame, raw_values, features, reference = read_dataset(args)

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(raw_values)
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(scaled_values)
    models, kmeans_curve = fit_models(scaled_values, reference, args)
    models["kmeans"]["centers_pca"] = pca.transform(
        np.asarray(models["kmeans"]["centers_scaled"])
    ).tolist()

    id_column = args.id_column if args.id_column in frame.columns else None
    dbscan_core_indices = set(models["dbscan"]["core_indices"])
    rows = []
    for index, (_, row) in enumerate(frame.iterrows()):
        rows.append(
            {
                "id": str(row[id_column]) if id_column else str(index + 1),
                "reference_profile": (
                    str(reference.iloc[index]) if reference is not None else None
                ),
                "features": {name: float(row[name]) for name in features},
                "pc1": float(coordinates[index, 0]),
                "pc2": float(coordinates[index, 1]),
                "labels": {
                    name: int(result["labels"][index])
                    for name, result in models.items()
                },
                "dbscan_point_type": (
                    "noise"
                    if models["dbscan"]["labels"][index] == -1
                    else "core"
                    if index in dbscan_core_indices
                    else "border"
                ),
                "hdbscan_membership_probability": float(
                    models["hdbscan"]["membership_probabilities"][index]
                ),
            }
        )

    scale_summary = []
    for index, name in enumerate(features):
        scale_summary.append(
            {
                "feature": name,
                "raw_min": float(np.min(raw_values[:, index])),
                "raw_max": float(np.max(raw_values[:, index])),
                "mean": float(scaler.mean_[index]),
                "scale": float(scaler.scale_[index]),
            }
        )

    result: dict[str, Any] = {
        "schema_version": 1,
        "dataset": {
            "name": args.csv.stem,
            "rows": len(frame),
            "features": features,
            "reference_column": args.reference_column if reference is not None else None,
            "reference_excluded_from_training": reference is not None,
        },
        "environment": {"scikit_learn": sklearn.__version__},
        "preprocessing": {
            "scaler": "StandardScaler",
            "features": scale_summary,
        },
        "pca": {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "components": [
                {
                    "feature": name,
                    "pc1_loading": float(pca.components_[0, index]),
                    "pc2_loading": float(pca.components_[1, index]),
                }
                for index, name in enumerate(features)
            ],
        },
        "models": models,
        "kmeans_inertia_by_k": kmeans_curve,
        "rows_data": rows,
        "training_seconds": round(perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Saved results for {len(frame)} rows to {args.output}")
    print(f"Features standardized: {', '.join(features)}")
    for name, model in models.items():
        silhouette = model["silhouette"]
        score = "n/a" if silhouette is None else f"{silhouette:.3f}"
        print(
            f"{name:12} clusters={model['cluster_count']} "
            f"noise={model['noise_count']} silhouette={score}"
        )
    print(
        "PCA variance retained by the first two components: "
        f"{sum(pca.explained_variance_ratio_):.1%}"
    )
    if reference is not None:
        print("Reference profiles were excluded from training and used only for ARI evaluation.")


if __name__ == "__main__":
    main()
