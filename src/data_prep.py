"""Módulo de limpieza y preparación de datos para real_state_lima_data.csv."""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd


# 5 variables de entorno seleccionadas (según esquema de variables relevantes)
SERVICE_COLS = [
    "supermarket",
    "transit_station",
    "hospital",
    "university",
    "school",
]

# Columnas descartadas por no aportar valor predictivo (identificadores, textos únicos o redundantes)
DISCARDED_COLS = [
    "inmobiliaria_nombre",
    "proyecto_nombre",
    "proyecto_direccion",
    "ubigeo_id",
    "fecha",
    "proyecto_tipo",
    "proyecto_medidas",
    "proyecto_dormitorios",
    "dep_disponibilidad",
    "dep_modelo",
    "bank",
    "restaurant",
]

EXTRA_DATA_PATH = Path("extra_real_state_data.csv")


def _parse_area(val: object) -> float:
    if pd.isna(val):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", str(val).replace(",", "."))
    return float(match.group(1)) if match else np.nan


def _parse_dormitorios(val: object) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.upper() == "N/A":
        return 0.0
    match = re.search(r"(\d+)", s)
    return float(match.group(1)) if match else np.nan


def _parse_piso(val: object) -> float:
    if pd.isna(val):
        return np.nan
    nums = [int(n) for n in re.findall(r"\d+", str(val))]
    if not nums:
        return np.nan
    return float(np.mean(nums))


def load_and_clean_data(csv_path: str | Path = "real_state_lima_data.csv") -> pd.DataFrame:
    """Carga el CSV inmobiliario de Lima, descarta columnas inútiles, limpia variables y une datos nuevos."""
    df = pd.read_csv(csv_path, encoding="utf-8")

    # Filtramos solo Departamentos antes de descartar proyecto_tipo
    df = df[df["proyecto_tipo"].astype(str).str.strip() == "Departamento"].copy()

    # Descartar explícitamente las columnas que no sirven para predecir
    cols_to_drop = [c for c in DISCARDED_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    df["area_m2"] = df["dep_area"].apply(_parse_area)
    df["dormitorios"] = df["dep_dormitorios"].apply(_parse_dormitorios)
    df["piso_num"] = df["dep_piso"].apply(_parse_piso)
    df["precio"] = pd.to_numeric(df["dep_precio"], errors="coerce")

    for col in ["latitude", "longitude", *SERVICE_COLS]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["precio", "area_m2", "dormitorios", "proyecto_distrito"]).copy()
    df = df[(df["precio"] > 0) & (df["area_m2"] > 10)].copy()

    piso_median = df["piso_num"].median()
    df["piso_num"] = df["piso_num"].fillna(piso_median)

    df["proyecto_distrito"] = df["proyecto_distrito"].astype(str).str.strip()
    df["proyecto_etapa"] = df["proyecto_etapa"].astype(str).str.strip()

    # Seleccionar únicamente las columnas útiles limpias
    keep_cols = [
        "proyecto_distrito",
        "proyecto_etapa",
        "area_m2",
        "dormitorios",
        "piso_num",
        "latitude",
        "longitude",
        *SERVICE_COLS,
        "precio",
    ]
    df = df[keep_cols].copy()

    # Unir registros agregados por el usuario desde la aplicación web (si existen)
    if EXTRA_DATA_PATH.exists():
        df_extra = pd.read_csv(EXTRA_DATA_PATH, encoding="utf-8")
        if not df_extra.empty:
            df = pd.concat([df, df_extra[keep_cols]], ignore_index=True)

    df["precio_m2"] = df["precio"] / df["area_m2"]
    df["total_servicios"] = df[SERVICE_COLS].sum(axis=1)

    return df.reset_index(drop=True)
