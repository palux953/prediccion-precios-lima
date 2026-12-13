"""Entrenamiento de modelos de Regresión Lineal, Machine Learning y Segmentación (K-Means)."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import SERVICE_COLS, load_and_clean_data


# Variables predictoras limpias (sin latitude/longitude en el modelo; se reservan para el mapa)
FEATURE_NUM_COLS = [
    "area_m2",
    "dormitorios",
    "piso_num",
    *SERVICE_COLS,
]
FEATURE_CAT_COLS = ["proyecto_distrito", "proyecto_etapa"]
TARGET_COL = "precio"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                FEATURE_CAT_COLS,
            ),
        ]
    )


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
    }


def train_and_save(
    csv_path: str | Path = "real_state_lima_data.csv",
    output_dir: str | Path = "models",
) -> dict:
    """Entrena modelos supervisados, segmentación K-Means y guarda artefactos."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(csv_path)
    X = df[FEATURE_NUM_COLS + FEATURE_CAT_COLS]
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Regresión Lineal": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=18, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.06, max_depth=5, random_state=42
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    trained_pipelines: dict[str, Pipeline] = {}
    predictions_sample = pd.DataFrame({"precio_real": y_test})

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics[name] = evaluate_model(y_test, y_pred)
        trained_pipelines[name] = pipe
        predictions_sample[name] = y_pred

    best_model_name = max(metrics, key=lambda k: metrics[k]["r2"])
    best_pipeline = trained_pipelines[best_model_name]

    # Segmentación de clientes (K-Means)
    cluster_features = ["precio", "area_m2", "dormitorios", "total_servicios"]
    cluster_scaler = StandardScaler()
    X_cluster = cluster_scaler.fit_transform(df[cluster_features])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster_id"] = kmeans.fit_predict(X_cluster)

    cluster_order = (
        df.groupby("cluster_id")["precio"].mean().sort_values().index.tolist()
    )
    segment_names = [
        "Segmento 1: Compacto / Precio de entrada",
        "Segmento 2: Medio / Familiar Estándar",
        "Segmento 3: Medio-Alto / Residencial",
        "Segmento 4: Premium / Lujo",
    ]
    cluster_map = {cid: segment_names[idx] for idx, cid in enumerate(cluster_order)}
    df["segmento_cliente"] = df["cluster_id"].map(cluster_map)

    district_defaults = (
        df.groupby("proyecto_distrito")[["latitude", "longitude", *SERVICE_COLS]]
        .median()
        .round(6)
        .to_dict(orient="index")
    )

    joblib.dump(best_pipeline, out_path / "best_price_model.joblib")
    joblib.dump(trained_pipelines["Regresión Lineal"], out_path / "linear_model.joblib")
    joblib.dump(
        {
            "kmeans": kmeans,
            "scaler": cluster_scaler,
            "features": cluster_features,
            "cluster_map": cluster_map,
        },
        out_path / "segmentation_model.joblib",
    )

    df.to_csv(out_path / "cleaned_lima_housing.csv", index=False, encoding="utf-8")
    predictions_sample.to_csv(out_path / "test_predictions.csv", index=False, encoding="utf-8")

    summary = {
        "total_registros_limpios": int(len(df)),
        "best_model": best_model_name,
        "metrics": metrics,
        "district_defaults": district_defaults,
    }
    (out_path / "model_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = train_and_save()
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    print(f"Mejor modelo: {result['best_model']}")
