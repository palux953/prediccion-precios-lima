# Predicción de precios de viviendas en Lima Metropolitana

Proyecto final del curso **Big Data** · IESTP Gilda Liliana Ballivián Rosado · Desarrollo de Sistemas de Información · Ciclo VI (2026)

Docente: Mg. David Huanasca Rivas

**Integrantes:** Carretero Carbajal, Paul Edwin · Montes Bravo, Raquel · Ormeño Sandoval, Giancarlos Giovanni · Salcedo Huachallanqui, Hermy · Vilcas Crispin, Nancy

## Descripción

Sistema de análisis de datos y Machine Learning que estima el precio de venta de departamentos en Lima Metropolitana a partir de su área, dormitorios, piso, distrito, etapa del proyecto y servicios cercanos. Se desarrolló con la metodología **CRISP-DM**.

- **Datos:** 6 012 registros de 700 proyectos inmobiliarios en 30 distritos ([Roman, 2025, Kaggle](https://www.kaggle.com/datasets/fidelroman/apartment-prices-in-lima-and-google-places), licencia MIT).
- **Modelos:** regresión lineal, Random Forest (mejor modelo, R² = 0,5907; MAE = S/ 65 588,60) y Gradient Boosting.
- **Segmentación:** K-Means con cuatro segmentos de clientes.
- **Aplicación web:** Streamlit, con cinco módulos (análisis y mapa, comparación de modelos, segmentación, simulador de tasación y reentrenamiento).

## Estructura del repositorio

| Archivo o carpeta | Contenido |
|---|---|
| `app.py` | Aplicación web en Streamlit |
| `requirements.txt` | Librerías necesarias |
| `real_state_lima_data.csv` | Conjunto de datos original |
| `src/` | Funciones de limpieza de datos y entrenamiento de respaldo |
| `models/` | Modelos entrenados en el cuaderno de Google Colab |
| `notebook/PROYECTO_FINAL_BIGDATA.ipynb` | Cuaderno de Google Colab con todo el análisis |
| `INICIAR_SISTEMA.bat` | Lanzador para ejecutar la aplicación en una PC con Windows |

## Ejecución local

1. Instalar Python 3.10 o superior (marcar "Add python.exe to PATH").
2. Doble clic en `INICIAR_SISTEMA.bat`. La primera vez instala las librerías (unos minutos).
3. Se abre el navegador en `http://localhost:8501`.

Alternativa por consola: `pip install -r requirements.txt` y luego `streamlit run app.py`.
