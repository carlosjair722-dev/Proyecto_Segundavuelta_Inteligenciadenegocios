# Análisis Predictivo y Dashboard de Riesgo de Enfermedades Respiratorias en México

## Descripción

Proyecto de análisis predictivo que estima el riesgo de enfermedades respiratorias agudas (IRA) por estado en México, integrando datos de calidad del aire (PM10), clima (temperatura y precipitación), población y casos respiratorios del periodo 2014–2019.

Se construyen 3 modelos de clasificación binaria (Regresión Logística, Random Forest, XGBoost) y se presentan los resultados en un dashboard interactivo con Streamlit.

## Enlaces del Proyecto

- **Dashboard Interactivo:** [Riesgo Respiratorio en México](https://proyectosegundavueltainteligenciadenegocios-b8bughwjbhtgslgcgl.streamlit.app/)
- **Documento del Proyecto:** [Reporte_Proyecto_Riesgo_Respiratorio.pdf](./Reporte_Proyecto_Riesgo_Respiratorio.pdf)

## Estructura del Proyecto

```
proyecto_entrega/
├── README.md                      # Este archivo
├── Reporte_Proyecto_Riesgo_Respiratorio.pdf # Reporte completo del proyecto
├── requirements.txt               # Dependencias de Python
├── modelado_riesgo_respiratorio.py # Script de modelado (EDA + modelos)
├── dashboard.py                   # Dashboard interactivo (Streamlit)
├── datos/
│   ├── dataset_modelo.csv         # Dataset final para modelar (192 filas × 10 cols)
│   ├── salud_incidencia_estatal.csv # Salud, 11 años (para series temporales)
│   ├── clima_estatal.csv          # Clima crudo
│   ├── clima_estatal_2014_2019.csv # Clima limpio/imputado
│   ├── aire_estatal.csv           # Aire crudo (PM10)
│   ├── aire_estatal_2014_2019.csv # Aire limpio con flag de imputación
│   ├── 1_inegi_poblacion_estatal.csv # Población INEGI 2020
│   └── mexico_states.geojson     # Geometrías de estados de México
├── resultados/                    # Gráficas y métricas (generado automáticamente)
│   ├── eda_*.png                  # Gráficas del EDA
│   ├── confusion_*.png            # Matrices de confusión
│   ├── curva_roc.png              # Curvas ROC comparativas
│   ├── importancia_variables.png  # Importancia de features
│   ├── metricas_modelos.csv       # Tabla comparativa de modelos
│   └── validacion_cruzada.csv     # Resultados de CV 5-fold
├── modelos/                       # Modelos entrenados (generado automáticamente)
│   ├── logistic.joblib
│   ├── rf.joblib
│   ├── xgb.joblib
│   ├── scaler.joblib
│   └── feature_names.joblib
└── scripts/                       # Scripts de adquisición de datos
    ├── integrar_dataset.py
    ├── extraer_anuario.py
    ├── descargar_clima_sih.py
    ├── descargar_aire_sinaica.py
    └── stations_sinaica.csv
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

### 1. Ejecutar el modelado

```bash
python modelado_riesgo_respiratorio.py
```

Esto genera:
- Gráficas del EDA en `resultados/`
- Modelos entrenados en `modelos/`
- Métricas comparativas en `resultados/metricas_modelos.csv`

### 2. Ejecutar el dashboard

```bash
streamlit run dashboard.py
```

El dashboard incluye:
- **Panorama General:** Mapa de México con riesgo por estado, KPIs, barras de incidencia
- **Series Temporales:** Evolución de IRA 2014–2024 por estado, tendencia nacional
- **Calidad del Aire:** Comparación de PM10 por estado (solo datos medidos)
- **Modelo Predictivo:** Métricas, matrices de confusión, curva ROC, predictor interactivo

## Fuentes de Datos

| Fuente | Institución | Descripción |
|--------|-------------|-------------|
| Salud | DGE / Secretaría de Salud | Incidencia de IRA (SUIVE), 2014–2024 |
| Clima | CONAGUA / SIH | Temperatura media y precipitación por estado |
| Aire | SINAICA / INECC | PM10 promedio anual por estación |
| Población | INEGI | Censo de Población y Vivienda 2020 |

## Decisiones de Diseño

- **Ventana temporal 2014–2019:** Excluye 2020+ por distorsión COVID
- **Target binario por mediana:** `riesgo = 1` si la incidencia supera la mediana nacional
- **Sin incidencia como predictor:** `incidencia_ira` genera el target → sería fuga de datos
- **PM10 es predictor débil:** 55% imputado, 10 estados sin monitoreo
- **Sin variables rezagadas:** Para mantener las 192 filas completas

## Resultados

Los 3 modelos logran un accuracy de ~84.6% con AUC-ROC entre 0.89–0.94. Los predictores más importantes son la densidad poblacional, la temperatura media y la precipitación.

## Autor

Proyecto académico de análisis de datos.
