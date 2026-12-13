"""Aplicación web Streamlit: Predicción de Precios de Viviendas en Lima Metropolitana."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_prep import EXTRA_DATA_PATH, SERVICE_COLS
from src.train_models import FEATURE_CAT_COLS, FEATURE_NUM_COLS, train_and_save


MODELS_DIR = Path("models")
CSV_PATH = Path("real_state_lima_data.csv")

st.set_page_config(
    page_title="Predicción de Precios de Viviendas - Lima",
    page_icon="🏢",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    summary_path = MODELS_DIR / "model_summary.json"
    expected_features = set(FEATURE_NUM_COLS + FEATURE_CAT_COLS)
    needs_retrain = not summary_path.exists()

    if not needs_retrain:
        try:
            best_model = joblib.load(MODELS_DIR / "best_price_model.joblib")
            joblib.load(MODELS_DIR / "linear_model.joblib")
            joblib.load(MODELS_DIR / "segmentation_model.joblib")
            model_features = set(getattr(best_model, "feature_names_in_", []))
            if model_features != expected_features:
                needs_retrain = True
        except Exception:
            # Modelos guardados con otra version de scikit-learn: se reentrenan localmente
            needs_retrain = True

    if needs_retrain:
        train_and_save(CSV_PATH, MODELS_DIR)
        best_model = joblib.load(MODELS_DIR / "best_price_model.joblib")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    linear_model = joblib.load(MODELS_DIR / "linear_model.joblib")
    seg_bundle = joblib.load(MODELS_DIR / "segmentation_model.joblib")
    df_clean = pd.read_csv(MODELS_DIR / "cleaned_lima_housing.csv")
    test_preds = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    return summary, best_model, linear_model, seg_bundle, df_clean, test_preds


summary, best_model, linear_model, seg_bundle, df, test_preds = load_artifacts()

st.title("🏢 Predicción de Precios de Viviendas en Lima Metropolitana")
st.caption(
    "Proyecto de Big Data | Análisis con Pandas, Regresión Lineal, Machine Learning y Segmentación de Clientes"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 1. Análisis y Mapa",
        "🤖 2. Regresión Lineal y ML",
        "👥 3. Segmentación de Clientes",
        "🎯 4. Simulador de Tasación",
        "➕ 5. Agregar Datos y Reentrenar",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: ANÁLISIS EXPLORATORIO CON PANDAS + MAPA INTERACTIVO
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Exploración del Mercado Inmobiliario de Lima")

    distritos_sel = st.multiselect(
        "Filtrar por distrito(s):",
        options=sorted(df["proyecto_distrito"].unique()),
        default=["Miraflores", "Santiago De Surco", "Jesus Maria", "San Miguel", "Cercado de lima"],
    )

    df_view = df[df["proyecto_distrito"].isin(distritos_sel)] if distritos_sel else df

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Viviendas analizadas", f"{len(df_view):,}")
    c2.metric("Distritos seleccionados", f"{df_view['proyecto_distrito'].nunique()}")
    c3.metric("Precio promedio", f"S/ {df_view['precio'].mean():,.0f}")
    c4.metric("Precio promedio por m²", f"S/ {df_view['precio_m2'].mean():,.0f}/m²")

    col_a, col_b = st.columns(2)
    with col_a:
        avg_dist = (
            df_view.groupby("proyecto_distrito", as_index=False)["precio"]
            .mean()
            .sort_values("precio", ascending=True)
        )
        fig_bar = px.bar(
            avg_dist,
            x="precio",
            y="proyecto_distrito",
            orientation="h",
            title="Precio Promedio de Departamentos por Distrito (S/)",
            labels={"precio": "Precio promedio (S/)", "proyecto_distrito": "Distrito"},
            color="precio",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_bar, width="stretch")

    with col_b:
        fig_scatter = px.scatter(
            df_view,
            x="area_m2",
            y="precio",
            color="proyecto_distrito",
            hover_data=["dormitorios", "piso_num", "proyecto_etapa"],
            title="Relación Área (m²) vs Precio (S/)",
            labels={"area_m2": "Área (m²)", "precio": "Precio (S/)"},
            opacity=0.65,
        )
        st.plotly_chart(fig_scatter, width="stretch")

    st.subheader("🗺️ Mapa de Proyectos en Lima Metropolitana")
    df_map = df_view.dropna(subset=["latitude", "longitude"]).rename(
        columns={"latitude": "lat", "longitude": "lon"}
    )
    if not df_map.empty:
        st.map(df_map[["lat", "lon"]].drop_duplicates(), zoom=11)

    with st.expander("Ver muestra de datos limpios (solo variables seleccionadas)"):
        st.dataframe(
            df_view[
                [
                    "proyecto_distrito",
                    "proyecto_etapa",
                    "area_m2",
                    "dormitorios",
                    "piso_num",
                    *SERVICE_COLS,
                    "precio",
                    "precio_m2",
                ]
            ].head(100),
            width="stretch",
        )

# ---------------------------------------------------------------------------
# TAB 2: REGRESIÓN LINEAL Y MACHINE LEARNING
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Comparación de Modelos Predictivos")
    st.info(f"Mejor modelo seleccionado automáticamente: **{summary['best_model']}**")

    metrics_rows = []
    for model_name, vals in summary["metrics"].items():
        metrics_rows.append(
            {
                "Modelo": model_name,
                "R² (Precisión explicada)": round(vals["r2"], 4),
                "MAE (Error Absoluto Medio S/)": f"S/ {vals['mae']:,.2f}",
                "RMSE (Raíz Error Cuadrático S/)": f"S/ {vals['rmse']:,.2f}",
            }
        )
    st.table(pd.DataFrame(metrics_rows))

    selected_model_plot = st.selectbox(
        "Visualizar predicciones Real vs. Predicho del modelo:",
        options=list(summary["metrics"].keys()),
        index=list(summary["metrics"].keys()).index(summary["best_model"]),
    )

    sample_plot = test_preds.sample(min(600, len(test_preds)), random_state=42)
    fig_pred = px.scatter(
        sample_plot,
        x="precio_real",
        y=selected_model_plot,
        title=f"Precio Real vs. Precio Predicho ({selected_model_plot})",
        labels={"precio_real": "Precio Real (S/)", selected_model_plot: "Precio Predicho (S/)"},
        opacity=0.6,
    )
    max_val = float(max(sample_plot["precio_real"].max(), sample_plot[selected_model_plot].max()))
    fig_pred.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=max_val,
        y1=max_val,
        line=dict(color="red", dash="dash"),
    )
    st.plotly_chart(fig_pred, width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: SEGMENTACIÓN DE CLIENTES (K-MEANS)
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Segmentación de Clientes y Oferta Inmobiliaria (K-Means)")

    seg_summary = (
        df.groupby("segmento_cliente", as_index=False)
        .agg(
            cantidad=("precio", "count"),
            precio_promedio=("precio", "mean"),
            area_promedio=("area_m2", "mean"),
            dormitorios_promedio=("dormitorios", "mean"),
        )
        .sort_values("precio_promedio")
    )
    seg_summary["precio_promedio"] = seg_summary["precio_promedio"].round(0)
    seg_summary["area_promedio"] = seg_summary["area_promedio"].round(1)
    seg_summary["dormitorios_promedio"] = seg_summary["dormitorios_promedio"].round(1)
    st.dataframe(seg_summary, width="stretch")

    fig_seg = px.scatter(
        df.sample(min(1500, len(df)), random_state=42),
        x="area_m2",
        y="precio",
        color="segmento_cliente",
        hover_data=["proyecto_distrito", "dormitorios"],
        title="Segmentos de Mercado por Área y Precio (K-Means, k=4)",
        labels={"area_m2": "Área (m²)", "precio": "Precio (S/)", "segmento_cliente": "Segmento"},
        opacity=0.7,
    )
    st.plotly_chart(fig_seg, width="stretch")

# ---------------------------------------------------------------------------
# TAB 4: SIMULADOR DE TASACIÓN EN VIVO
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Simulador de Predicción de Precio de Vivienda")
    st.write(
        "Ingresa las características de un departamento para estimar su precio justo de mercado "
        "y compararlo entre Regresión Lineal y el mejor modelo de Machine Learning."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        distrito = st.selectbox("Distrito", sorted(df["proyecto_distrito"].unique()), key="sim_dist")
        etapa = st.selectbox("Etapa del proyecto", sorted(df["proyecto_etapa"].unique()), key="sim_etapa")
    with col2:
        area_m2 = st.number_input("Área (m²)", min_value=20.0, max_value=500.0, value=75.0, step=1.0, key="sim_area")
        dormitorios = st.selectbox("Dormitorios", [1, 2, 3, 4], index=1, key="sim_dorm")
    with col3:
        piso_num = st.number_input("Piso", min_value=1, max_value=35, value=5, step=1, key="sim_piso")
        horizonte_anios = st.selectbox(
            "Proyección a futuro (años)",
            options=[0, 1, 2, 3, 5],
            format_func=lambda a: "Hoy (precio actual)" if a == 0 else f"En {a} {'año' if a == 1 else 'años'}",
            index=1,
            key="sim_anios",
        )

    tasa_anual = st.slider(
        "Tasa de variación / plusvalía anual estimada (%)",
        min_value=0.0,
        max_value=12.0,
        value=4.5,
        step=0.5,
        help="Porcentaje estimado de valorización anual del inmueble para proyectar su precio a 1 o más años.",
        key="sim_tasa",
    )

    defaults = summary["district_defaults"][distrito]
    with st.expander("Indicador de servicios cercanos (Google Places)"):
        # En el dataset las columnas de servicios tienen el mismo valor en cada registro,
        # por eso se ingresa un solo indicador (0 a 20) que se aplica a todas.
        indicador_sim = st.number_input(
            "Lugares de interés cercanos (0 a 20). Por defecto: mediana del distrito",
            min_value=0,
            max_value=20,
            value=int(round(defaults[SERVICE_COLS[0]])),
            step=1,
            key="sim_indicador",
        )
        servicios_input = {scol: indicador_sim for scol in SERVICE_COLS}

    if st.button("Calcular Tasación Estimada", type="primary"):
        row_input = pd.DataFrame(
            [
                {
                    "area_m2": float(area_m2),
                    "dormitorios": float(dormitorios),
                    "piso_num": float(piso_num),
                    **servicios_input,
                    "proyecto_distrito": distrito,
                    "proyecto_etapa": etapa,
                }
            ]
        )

        pred_ml = float(best_model.predict(row_input)[0])
        pred_lr = float(linear_model.predict(row_input)[0])
        factor = (1.0 + tasa_anual / 100.0) ** horizonte_anios
        pred_ml_futuro = pred_ml * factor
        pred_lr_futuro = pred_lr * factor
        total_serv = sum(servicios_input.values())

        X_seg = seg_bundle["scaler"].transform(
            np.array([[pred_ml, float(area_m2), float(dormitorios), float(total_serv)]])
        )
        cluster_id = int(seg_bundle["kmeans"].predict(X_seg)[0])
        segmento = seg_bundle["cluster_map"][cluster_id]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric(f"Precio Actual ({summary['best_model']})", f"S/ {pred_ml:,.0f}")
        r2.metric("Precio Actual (Regresión Lineal)", f"S/ {pred_lr:,.0f}")
        r3.metric(
            f"Proyección a {horizonte_anios} {'año' if horizonte_anios == 1 else 'años'}",
            f"S/ {pred_ml_futuro:,.0f}",
            delta=f"+S/ {pred_ml_futuro - pred_ml:,.0f} ({(factor - 1) * 100:.1f}%)" if horizonte_anios > 0 else None,
        )
        r4.metric("Precio por m² estimado", f"S/ {pred_ml_futuro / area_m2:,.0f}/m²")

        st.success(f"Perfil / Segmento asignado: **{segmento}**")

        # Evolución estimada Hoy vs 1 año vs 2 años
        anios_tabla = sorted(set([0, 1, 2, horizonte_anios]))
        df_proy = pd.DataFrame(
            [
                {
                    "Horizonte": "Hoy (Año 0)" if a == 0 else f"Año {a}",
                    "Precio Estimado ML (S/)": round(pred_ml * ((1.0 + tasa_anual / 100.0) ** a), 0),
                    "Regresión Lineal (S/)": round(pred_lr * ((1.0 + tasa_anual / 100.0) ** a), 0),
                }
                for a in anios_tabla
            ]
        )
        st.caption(
            f"Nota: El modelo de Machine Learning estima el precio base según las características del inmueble; "
            f"la proyección a futuro aplica una plusvalía compuesta de {tasa_anual:.1f}% anual."
        )
        st.dataframe(df_proy, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 5: AGREGAR NUEVOS DATOS Y REENTRENAR
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Agregar Nuevos Registros de Viviendas y Reentrenar Modelos")
    st.write(
        "Registra nuevos departamentos reales para ampliar el dataset y reentrenar los modelos "
        "antes de realizar la siguiente predicción."
    )

    with st.form("form_agregar_dato"):
        f1, f2, f3 = st.columns(3)
        with f1:
            n_distrito = st.selectbox("Distrito", sorted(df["proyecto_distrito"].unique()), key="add_dist")
            n_etapa = st.selectbox("Etapa del proyecto", sorted(df["proyecto_etapa"].unique()), key="add_etapa")
        with f2:
            n_area = st.number_input("Área (m²)", min_value=20.0, max_value=500.0, value=80.0, step=1.0, key="add_area")
            n_dorm = st.selectbox("Dormitorios", [1, 2, 3, 4], index=1, key="add_dorm")
        with f3:
            n_piso = st.number_input("Piso", min_value=1, max_value=35, value=6, step=1, key="add_piso")
            n_precio = st.number_input("Precio real (S/)", min_value=50000.0, max_value=10000000.0, value=450000.0, step=5000.0, key="add_precio")

        n_defaults = summary["district_defaults"][n_distrito]
        indicador_add = st.number_input(
            "Indicador de servicios cercanos (0 a 20)",
            min_value=0,
            max_value=20,
            value=int(round(n_defaults[SERVICE_COLS[0]])),
            step=1,
            key="add_indicador",
        )
        n_servs = {scol: indicador_add for scol in SERVICE_COLS}

        submitted = st.form_submit_button("Guardar Nuevo Registro")
        if submitted:
            new_row = pd.DataFrame(
                [
                    {
                        "proyecto_distrito": n_distrito,
                        "proyecto_etapa": n_etapa,
                        "area_m2": float(n_area),
                        "dormitorios": float(n_dorm),
                        "piso_num": float(n_piso),
                        "latitude": float(n_defaults["latitude"]),
                        "longitude": float(n_defaults["longitude"]),
                        **n_servs,
                        "precio": float(n_precio),
                    }
                ]
            )
            if EXTRA_DATA_PATH.exists():
                df_extra = pd.read_csv(EXTRA_DATA_PATH, encoding="utf-8")
                df_extra = pd.concat([df_extra, new_row], ignore_index=True)
            else:
                df_extra = new_row
            df_extra.to_csv(EXTRA_DATA_PATH, index=False, encoding="utf-8")
            st.success("Registro guardado en extra_real_state_data.csv. Ahora presiona 'Reentrenar Modelos'.")

    if EXTRA_DATA_PATH.exists():
        df_extra_view = pd.read_csv(EXTRA_DATA_PATH, encoding="utf-8")
        st.write(f"Registros agregados por ti hasta ahora: **{len(df_extra_view)}**")
        st.dataframe(df_extra_view, width="stretch")

    if st.button("🔄 Reentrenar Modelos con Todos los Datos", type="primary"):
        with st.spinner("Reentrenando Regresión Lineal, Random Forest, Gradient Boosting y K-Means..."):
            train_and_save(CSV_PATH, MODELS_DIR)
            st.cache_resource.clear()
        st.success("¡Modelos reentrenados exitosamente! Ya puedes ir al Simulador (Pestaña 4) para predecir.")
        st.rerun()
