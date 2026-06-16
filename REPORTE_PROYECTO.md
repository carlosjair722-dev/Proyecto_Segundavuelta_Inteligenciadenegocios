# Reporte del Proyecto: Analisis Predictivo y Dashboard de Riesgo de Enfermedades Respiratorias en Mexico

---

## Portada

**Titulo:** Analisis Predictivo y Dashboard de Riesgo de Enfermedades Respiratorias en Mexico

**Objetivo:** Construir un modelo de clasificacion que estime el riesgo de enfermedades respiratorias por estado, integrando calidad del aire, clima, poblacion y casos respiratorios, y presentarlo en un dashboard interactivo.

**Periodo de estudio:** 2014 - 2019

**Herramientas:** Python 3.12, scikit-learn, XGBoost, Streamlit, Plotly

---

## 1. Introduccion

Las infecciones respiratorias agudas (IRA) representan una de las principales causas de morbilidad en Mexico, con tasas de incidencia que varian significativamente entre estados. Factores ambientales como la calidad del aire (particulas PM10), las condiciones climaticas (temperatura y precipitacion), y factores demograficos (densidad poblacional) pueden influir en la distribucion geografica del riesgo.

Este proyecto integra cuatro fuentes de datos oficiales mexicanas para construir un modelo predictivo de clasificacion binaria que identifique estados con riesgo alto de IRA, y presenta los resultados en un dashboard interactivo que permite explorar las tendencias y patrones espaciotemporales.

### Justificacion

- Mexico presenta una alta variabilidad en la incidencia de IRA entre estados (desde 10,565 hasta 44,637 por 100,000 habitantes)
- La calidad del monitoreo ambiental es desigual: solo 22 de 32 estados tienen estaciones de medicion de PM10
- Un modelo predictivo permite identificar factores de riesgo y priorizar intervenciones de salud publica

---

## 2. Objetivo

### Objetivo General
Desarrollar un sistema de analisis predictivo que clasifique el riesgo de enfermedades respiratorias agudas por estado en Mexico, integrando datos de calidad del aire, clima, poblacion y morbilidad.

### Objetivos Especificos
1. Integrar y limpiar datos de 4 fuentes oficiales (DGE, CONAGUA, SINAICA, INEGI)
2. Realizar un analisis exploratorio de datos (EDA) que identifique patrones y correlaciones
3. Implementar ingenieria de caracteristicas para mejorar la capacidad predictiva
4. Entrenar y evaluar 3 modelos de clasificacion: Regresion Logistica, Random Forest y XGBoost
5. Construir un dashboard interactivo con mapas, series temporales y un predictor de riesgo

---

## 3. Descripcion de Datasets

Se integraron **4 fuentes de datos oficiales**, todas unidas por estado (clave INEGI 1-32) y ano, en la ventana 2014-2019.

### 3.1 Salud - Variable Objetivo

| Atributo | Detalle |
|----------|---------|
| **Fuente** | Direccion General de Epidemiologia (DGE), Secretaria de Salud |
| **Sistema** | Anuario de Morbilidad (SUIVE) |
| **URL** | https://epidemiologia.salud.gob.mx/anuario/html/index.html |
| **Variable** | Incidencia de IRA (CIE-10 J00-J06, J20, J21) por 100,000 habitantes |
| **Cobertura** | 32 estados, 2014-2024 (11 anos) |
| **Obtencion** | Exportacion manual de PDFs + parsing con `scripts/extraer_anuario.py` |
| **Archivo** | `datos/salud_incidencia_estatal.csv` |

La variable objetivo `riesgo` se deriva de la incidencia: `riesgo = 1` si la incidencia del estado-ano supera la **mediana** de las 192 observaciones, resultando en clases perfectamente balanceadas (96/96).

### 3.2 Clima

| Atributo | Detalle |
|----------|---------|
| **Fuente** | CONAGUA - Sistema de Informacion Hidrologica (SIH) |
| **URL** | https://sih.conagua.gob.mx/basedatos/Climas/ |
| **Variables** | Temperatura media anual (C), Precipitacion total anual (mm) |
| **Cobertura** | 32 estados, 2014-2019 |
| **Obtencion** | Descarga automatica con `scripts/descargar_clima_sih.py` |
| **Imputacion** | Temperatura ~12% imputada, Precipitacion ~9% |
| **Archivos** | `datos/clima_estatal.csv` (crudo), `datos/clima_estatal_2014_2019.csv` (limpio) |

### 3.3 Aire

| Atributo | Detalle |
|----------|---------|
| **Fuente** | SINAICA / INECC |
| **URL** | https://sinaica.inecc.gob.mx/pags/datGrafs.php |
| **Variable** | PM10 promedio anual (ug/m3) |
| **Cobertura** | 22 de 32 estados con datos reales |
| **Obtencion** | API POST replicada del paquete R `rsinaica`, via `scripts/descargar_aire_sinaica.py` |
| **Imputacion** | 54.7% de las celdas imputadas; 10 estados con 100% imputacion (promedio nacional) |
| **Archivos** | `datos/aire_estatal.csv` (crudo), `datos/aire_estatal_2014_2019.csv` (con flag de imputacion) |

**Nota importante:** El catalogo de estaciones proviene del paquete `rsinaica` (Diego Valle-Jones), originalmente obtenido de SINAICA via solicitud de transparencia (INFOMEX 1612100005118).

### 3.4 Poblacion

| Atributo | Detalle |
|----------|---------|
| **Fuente** | INEGI - Censo de Poblacion y Vivienda 2020 |
| **Variables** | Poblacion total, Densidad poblacional (hab/km2) |
| **Cobertura** | 32 estados |
| **Nota** | Valor fijo por estado (la densidad no cambia significativamente en 6 anos) |
| **Archivo** | `datos/1_inegi_poblacion_estatal.csv` |

### 3.5 Dataset Integrado Final

El dataset final `datos/dataset_modelo.csv` contiene **192 filas** (32 estados x 6 anos) y **10 columnas** con **cero valores nulos**.

| Columna | Tipo | Descripcion | Uso |
|---------|------|-------------|-----|
| `cve_ent` | int | Clave INEGI (1-32) | Identificador |
| `estado` | str | Nombre del estado | Identificador |
| `anio` | int | Ano (2014-2019) | Identificador |
| `temp_media` | float | Temperatura media anual (C) | **Predictor** |
| `precip_total` | float | Precipitacion total anual (mm) | **Predictor** |
| `pm10_promedio` | float | PM10 promedio anual (ug/m3) | **Predictor (debil)** |
| `pobtot` | int | Poblacion total | **Predictor** |
| `densidad` | float | Densidad poblacional (hab/km2) | **Predictor** |
| `incidencia_ira` | float | Incidencia IRA por 100k | Origen del target (excluido) |
| `riesgo` | int | Variable objetivo (0/1) | **Target** |

---

## 4. Metodologia

### 4.1 Integracion y Limpieza de Datos

1. **Homologacion de estados:** Se unieron las 4 fuentes usando la clave INEGI (1-32) como llave de union por estado y ano
2. **Ventana temporal:** Se restringio a 2014-2019, excluyendo 2020+ por distorsion COVID-19 (los confinamientos alteraron tanto el registro de IRA como la operacion de estaciones climaticas)
3. **Imputacion de faltantes:** Valores faltantes rellenados con el promedio del estado; estados sin ningun dato rellenados con el promedio nacional
4. **Limpieza de outliers:** Valores fuera de rango fisico tratados como faltantes antes de imputar
5. **Exclusion de fuga de datos:** La incidencia por grupo de edad NO se incluyo como predictor ya que son componentes de la incidencia general

### 4.2 Analisis Exploratorio de Datos (EDA)

Se realizo un EDA completo que incluye:

- **Estadisticas descriptivas** de los 5 predictores y la incidencia
- **Distribuciones** (histogramas) de cada predictor
- **Matriz de correlacion** entre predictores e incidencia
- **Balance del target:** 96 observaciones por clase (perfecto balance 50/50)
- **Tendencia temporal** de la incidencia IRA (2014-2019): tendencia general a la baja
- **Boxplots** de predictores por nivel de riesgo
- **Heatmap** de incidencia por estado y ano
- **Analisis de imputacion** de PM10: 54.7% imputado, 10 estados sin datos

#### Estadisticas Descriptivas de los Predictores

| Estadistica | temp_media | precip_total | pm10_promedio | pobtot | densidad |
|-------------|-----------|--------------|---------------|--------|----------|
| Media | 21.45 | 857.56 | 42.63 | 3,937,938 | 310.95 |
| Desv. Est. | 4.05 | 443.35 | 12.54 | 3,234,819 | 1,071.14 |
| Minimo | 13.11 | 105.28 | 6.52 | 731,391 | 10.80 |
| Mediana | 21.40 | 832.44 | 42.63 | 3,054,892 | 67.10 |
| Maximo | 28.65 | 2,429.87 | 77.91 | 16,992,418 | 6,201.98 |

**Hallazgos clave del EDA:**
- La incidencia de IRA muestra una tendencia descendente de 2014 a 2019 a nivel nacional
- La densidad poblacional tiene distribucion muy sesgada (CDMX = 6,202 hab/km2 vs mediana de 67)
- PM10 muestra poca variabilidad por la alta tasa de imputacion (mediana = promedio nacional = 42.63)
- La temperatura y precipitacion muestran correlaciones debiles con la incidencia

### 4.3 Ingenieria de Caracteristicas

Se crearon 5 variables adicionales a partir de los 5 predictores originales:

| Variable Derivada | Descripcion | Justificacion |
|-------------------|-------------|---------------|
| `temp_media_ma2` | Media movil de 2 anos de temperatura por estado | Captura tendencia climatica suavizada |
| `precip_total_ma2` | Media movil de 2 anos de precipitacion por estado | Captura tendencia de lluvias suavizada |
| `log_pobtot` | log(1 + poblacion) | Reduce asimetria de la distribucion |
| `log_densidad` | log(1 + densidad) | Reduce asimetria extrema (CDMX) |
| `temp_x_pm10` | Temperatura x PM10 | Captura interaccion calor-contaminacion |

Se utilizo `min_periods=1` en la media movil para **no perder filas** (las 192 filas se mantienen intactas).

**No se incluyeron variables rezagadas** (incidencia del ano anterior) para mantener las 192 observaciones completas, dado que el dataset ya es pequeno.

**Total de features finales: 10** (5 originales + 5 derivadas)

### 4.4 Division de Datos

- **Train/Test Split:** 80/20 estratificado por la variable objetivo
- **Train:** 153 muestras (76 bajo + 77 alto)
- **Test:** 39 muestras (20 bajo + 19 alto)
- **Semilla aleatoria:** 42 (para reproducibilidad)

### 4.5 Modelos de Clasificacion

#### Modelo 1: Regresion Logistica
- Regularizacion L2 (C=1.0)
- Solver LBFGS, max_iter=1000
- **Features escaladas** con StandardScaler (media=0, varianza=1)
- Interpreta: coeficientes indican la direccion y magnitud del efecto de cada variable

#### Modelo 2: Random Forest
- 200 arboles de decision
- Profundidad maxima: 5 (evitar sobreajuste)
- Minimo 5 muestras por hoja
- Features sin escalar (invariante a escala)

#### Modelo 3: XGBoost
- 200 iteraciones de boosting
- Profundidad maxima: 3
- Tasa de aprendizaje: 0.1
- Subsampleo: 80% de filas y columnas
- Metrica de evaluacion: log-loss

---

## 5. Evaluacion de Modelos

### 5.1 Metricas en el Conjunto de Test

| Modelo | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|--------|----------|-----------|--------|----------|---------|
| **Regresion Logistica** | 0.8462 | 0.8095 | 0.8947 | 0.8500 | **0.9447** |
| **Random Forest** | 0.8462 | 0.8421 | 0.8421 | 0.8421 | 0.9184 |
| **XGBoost** | 0.8462 | **0.8824** | 0.7895 | 0.8333 | 0.8921 |

**Observaciones:**
- Los 3 modelos alcanzan el mismo accuracy (84.6%), lo cual es notable
- La **Regresion Logistica** tiene el mejor AUC-ROC (0.945) y el mejor recall (89.5%), lo que la hace mas adecuada para detectar estados de riesgo alto (minimiza falsos negativos)
- **XGBoost** tiene la mejor precision (88.2%), pero menor recall
- **Random Forest** ofrece un balance equilibrado entre precision y recall

### 5.2 Matrices de Confusion

**Regresion Logistica:**
|  | Pred: Bajo | Pred: Alto |
|--|-----------|-----------|
| **Real: Bajo** | 16 | 4 |
| **Real: Alto** | 2 | 17 |

**Random Forest:**
|  | Pred: Bajo | Pred: Alto |
|--|-----------|-----------|
| **Real: Bajo** | 17 | 3 |
| **Real: Alto** | 3 | 16 |

**XGBoost:**
|  | Pred: Bajo | Pred: Alto |
|--|-----------|-----------|
| **Real: Bajo** | 18 | 2 |
| **Real: Alto** | 4 | 15 |

### 5.3 Validacion Cruzada (5-fold estratificada)

La validacion cruzada proporciona una estimacion mas robusta del desempeno, usando todo el dataset:

| Modelo | CV Accuracy | CV F1 | CV AUC-ROC |
|--------|-------------|-------|------------|
| Regresion Logistica | 0.7754 +/- 0.0627 | 0.7815 +/- 0.0584 | 0.8530 +/- 0.0671 |
| Random Forest | 0.8069 +/- 0.0703 | 0.7998 +/- 0.0847 | 0.9123 +/- 0.0512 |
| **XGBoost** | **0.8225 +/- 0.0464** | **0.8214 +/- 0.0590** | **0.9026 +/- 0.0420** |

**En validacion cruzada, XGBoost es el modelo mas robusto** con la menor varianza y el mejor accuracy y F1 promedio.

### 5.4 Importancia de Variables

Los predictores mas importantes (consistente entre modelos):

1. **Densidad poblacional** (`densidad`, `log_densidad`): El predictor mas influyente. Estados con alta densidad tienden a tener mayor riesgo
2. **Temperatura media** (`temp_media`, `temp_media_ma2`): Temperaturas bajas se asocian a mayor riesgo (inverso al tropico)
3. **Poblacion total** (`pobtot`, `log_pobtot`): Correlacionado con densidad
4. **Precipitacion** (`precip_total`, `precip_total_ma2`): Influencia moderada
5. **PM10** (`pm10_promedio`): Predictor debil debido a la alta tasa de imputacion (54.7%)

**Hallazgo sobre PM10:** La debilidad de PM10 como predictor no indica que la contaminacion sea irrelevante para la salud respiratoria, sino que refleja la limitacion del monitoreo ambiental en Mexico. Solo 22 de 32 estados tienen estaciones funcionales, y los 10 estados sin datos usan un valor constante (promedio nacional), lo que elimina su poder discriminativo.

---

## 6. Dashboard Interactivo

El dashboard fue construido con **Streamlit + Plotly** y contiene 4 secciones:

### 6.1 Panorama General
- **KPIs:** Numero de estados con riesgo alto, incidencia promedio, PM10 promedio, estado de mayor riesgo
- **Mapa coropletico** de Mexico con geometrias reales, coloreado por nivel de riesgo (verde = bajo, rojo = alto)
- **Barras horizontales** de incidencia por estado, coloreadas por riesgo
- **Filtros:** Ano (slider 2014-2019), estados (multiselect)

### 6.2 Series Temporales
- **Serie de incidencia IRA** por estado seleccionado, usando los 11 anos de datos (2014-2024)
- **Anotacion visual** del periodo COVID-19 (2020+)
- **Tendencia nacional** con banda de desviacion estandar

### 6.3 Calidad del Aire
- **Barras de PM10** por estado, mostrando solo los 22 estados con datos medidos
- **Linea de referencia OMS** (50 ug/m3)
- **Evolucion temporal** del PM10 nacional
- **Tabla de cobertura** de monitoreo

### 6.4 Modelo Predictivo
- **Tarjetas** con metricas F1 por modelo
- **Grafico de barras** comparativo de todas las metricas
- **Curva ROC** superpuesta de los 3 modelos
- **Matrices de confusion** interactivas (seleccion por modelo)
- **Importancia de variables**
- **Predictor interactivo:** Ingresa valores de predictores y obtiene una prediccion de riesgo en tiempo real

### Como ejecutar el dashboard:
```bash
streamlit run dashboard.py
```

---

## 7. Limitaciones y Discusion

### 7.1 Tamano del Dataset
Con solo 192 observaciones (32 estados x 6 anos), el dataset es pequeno para modelos complejos. Sin embargo:
- Los modelos logran metricas robustas (~84% accuracy)
- La validacion cruzada confirma que no hay sobreajuste severo
- Se limito la profundidad de los arboles (max_depth=3-5) para evitar sobreajuste

### 7.2 PM10 Altamente Imputado
El 54.7% de los valores de PM10 son imputados, y 10 estados no tienen ningun dato real. Esto convierte a PM10 en un predictor debil. **Esto es un hallazgo valido** que refleja la falta de infraestructura de monitoreo ambiental en Mexico, no un error metodologico.

### 7.3 Target por Mediana
La definicion de "riesgo alto" como incidencia superior a la mediana nacional garantiza clases balanceadas pero puede ser conservadora. Una alternativa seria usar el percentil 75 para identificar solo los estados con incidencia verdaderamente elevada.

### 7.4 Variables Estaticas
La poblacion y densidad son del Censo 2020 y se aplican como constantes. Esto es aceptable para un periodo de 6 anos donde la demografia cambia poco, pero limita la capacidad del modelo para capturar cambios demograficos.

### 7.5 Exclusion de 2020+
La pandemia COVID-19 distorsiono tanto la vigilancia epidemiologica (menos consultas) como el monitoreo climatico. La exclusion de 2020+ es una decision de diseno justificada, pero limita la aplicabilidad del modelo a periodos post-pandemia.

---

## 8. Conclusiones

1. **Es posible predecir el riesgo de IRA** por estado usando variables ambientales y demograficas, con un accuracy de ~84% y AUC-ROC de ~0.90-0.94

2. **La densidad poblacional es el predictor mas importante**, seguida de la temperatura media. Los estados mas densos y con temperaturas bajas tienden a tener mayor incidencia de IRA

3. **PM10 es un predictor debil** por limitaciones del monitoreo, no por irrelevancia clinica. Mejorar la red de monitoreo ambiental en Mexico fortaleceria futuros modelos predictivos

4. **La Regresion Logistica es sorprendentemente competitiva** frente a Random Forest y XGBoost. Esto sugiere que la relacion entre predictores y riesgo es aproximadamente lineal, y que los modelos mas complejos no aportan ventaja significativa con tan pocas observaciones

5. **XGBoost es el modelo mas robusto** en validacion cruzada, con la menor varianza en las metricas. Se recomienda como modelo de produccion

6. **El dashboard interactivo** permite explorar visualmente las tendencias, comparar estados, y realizar predicciones en tiempo real, cumpliendo con el objetivo de comunicar los resultados de forma accesible

---

## 9. Referencias

1. **Direccion General de Epidemiologia (DGE).** Anuario de Morbilidad, Sistema Unico de Informacion para la Vigilancia Epidemiologica (SUIVE). Secretaria de Salud, Mexico. https://epidemiologia.salud.gob.mx/anuario/html/index.html

2. **Comision Nacional del Agua (CONAGUA).** Sistema de Informacion Hidrologica (SIH). Datos climatologicos por estacion. https://sih.conagua.gob.mx/basedatos/Climas/

3. **Sistema Nacional de Informacion de la Calidad del Aire (SINAICA).** Instituto Nacional de Ecologia y Cambio Climatico (INECC). Datos de contaminantes atmosfericos. https://sinaica.inecc.gob.mx/

4. **Instituto Nacional de Estadistica y Geografia (INEGI).** Censo de Poblacion y Vivienda 2020. https://www.inegi.org.mx/programas/ccpv/2020/

5. **Valle-Jones, Diego.** Paquete `rsinaica` para R. Catalogo de estaciones de monitoreo SINAICA. https://github.com/diegovalle/rsinaica

6. **Pedregosa, F. et al. (2011).** Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.

7. **Chen, T. & Guestrin, C. (2016).** XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.

---

## Anexo A: Inventario de Archivos Generados

### Resultados (`resultados/`)
| Archivo | Descripcion |
|---------|-------------|
| `eda_distribuciones.png` | Histogramas de predictores y balance del target |
| `eda_correlacion.png` | Matriz de correlacion (heatmap) |
| `eda_tendencia_incidencia.png` | Tendencia de incidencia IRA 2014-2019 |
| `eda_boxplots_riesgo.png` | Boxplots de predictores por nivel de riesgo |
| `eda_heatmap_incidencia.png` | Heatmap de incidencia por estado y ano |
| `confusion_lr.png` | Matriz de confusion - Regresion Logistica |
| `confusion_rf.png` | Matriz de confusion - Random Forest |
| `confusion_xgb.png` | Matriz de confusion - XGBoost |
| `curva_roc.png` | Curvas ROC comparativas de los 3 modelos |
| `importancia_variables.png` | Importancia de variables por modelo |
| `metricas_modelos.csv` | Tabla comparativa de metricas (test set) |
| `validacion_cruzada.csv` | Resultados de validacion cruzada 5-fold |
| `estadisticas_descriptivas.csv` | Estadisticas descriptivas de los predictores |

### Modelos (`modelos/`)
| Archivo | Descripcion |
|---------|-------------|
| `logistic.joblib` | Modelo de Regresion Logistica entrenado |
| `rf.joblib` | Modelo Random Forest entrenado |
| `xgb.joblib` | Modelo XGBoost entrenado |
| `scaler.joblib` | StandardScaler ajustado a los datos de entrenamiento |
| `feature_names.joblib` | Lista de nombres de features usadas |

---

## Anexo B: Instrucciones de Reproduccion

### Requisitos
```bash
pip install -r requirements.txt
```

### Paso 1: Ejecutar el modelado
```bash
python modelado_riesgo_respiratorio.py
```
Genera todas las graficas en `resultados/` y los modelos en `modelos/`.

### Paso 2: Ejecutar el dashboard
```bash
streamlit run dashboard.py
```
Abre el dashboard interactivo en el navegador (tipicamente en http://localhost:8501).

### Paso 3 (opcional): Regenerar el dataset desde crudos
```bash
python scripts/integrar_dataset.py
```
Solo necesario si se modifican los datos de origen.
