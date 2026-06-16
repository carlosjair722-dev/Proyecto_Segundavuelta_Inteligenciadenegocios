# CONTEXTO DEL PROYECTO — Léeme antes de continuar

> **Para el agente de IDE (Antigravity) y para mí (Leo):** este documento captura
> TODO lo que ya se hizo, cómo se hizo y POR QUÉ. La fase de datos está **terminada**:
> hay un dataset limpio, integrado y listo para modelar. **No vuelvas a descargar ni
> re-procesar los datos crudos.** Construye a partir de `datos/dataset_modelo.csv`.
> Respeta las decisiones documentadas aquí; si necesitas cambiar alguna, hazlo de forma
> explícita y justificada, no por defecto.

---

## 1. El proyecto

**Título:** Análisis predictivo y dashboard de riesgo de enfermedades respiratorias en México.

**Objetivo:** Construir un modelo de clasificación que estime el riesgo de enfermedades
respiratorias por estado, integrando calidad del aire, clima, población y casos
respiratorios, y presentarlo en un dashboard interactivo.

**Variable objetivo:** `riesgo` ∈ {0, 1}. 1 = riesgo alto, 0 = bajo/moderado.

---

## 2. Estado actual (contra la rúbrica)

| Componente | Estado |
|---|---|
| Integración de ≥3 fuentes (aquí son 4) | ✅ Hecho |
| Preprocesamiento (limpieza, homologación, faltantes) | ✅ Hecho |
| Dataset integrado con variable objetivo | ✅ Hecho (`dataset_modelo.csv`) |
| Análisis exploratorio (EDA) | ⬜ FALTA |
| Ingeniería de características (rezagos, medias móviles) | 🟡 Parcial (faltan rezagos/medias móviles) |
| 3 modelos (Reg. Logística, Random Forest, XGBoost) | ⬜ FALTA |
| Evaluación (accuracy, precision, recall, F1, matriz confusión, AUC-ROC) | ⬜ FALTA |
| Dashboard interactivo | ⬜ FALTA |
| Reporte PDF | ⬜ FALTA |
| Video demostrativo | ⬜ FALTA (lo hace Leo) |
| Repositorio GitHub + README | ⬜ FALTA |

---

## 3. Las cuatro fuentes de datos (trazabilidad)

Todas se integraron **por estado (clave INEGI 1–32) y año**, en la ventana **2014–2019**.

### 3.1 Salud — variable objetivo
- **Fuente oficial:** Dirección General de Epidemiología (DGE), Secretaría de Salud.
  Anuario de Morbilidad (SUIVE). Consulta interactiva en
  `https://epidemiologia.salud.gob.mx/anuario/html/index.html`.
- **Qué es:** Incidencia (tasa por 100,000 hab.) de Infecciones Respiratorias Agudas
  (IRA, CIE-10 J00–J06, J20, J21) por entidad federativa, 2014–2024.
- **Cómo se obtuvo:** se exportó a mano un PDF por año (vista "Incidencia") y se
  parsearon con `scripts/extraer_anuario.py` → `datos/salud_incidencia_estatal.csv`.
- **Nota:** la columna `incidencia_general` es la tasa total del estado; existen además
  columnas por grupo de edad (NO usar como predictores, ver §5).

### 3.2 Clima
- **Fuente oficial:** CONAGUA — Sistema de Información Hidrológica (SIH).
  Catálogo: `https://sih.conagua.gob.mx/basedatos/Climas/0_Catalogo_de_estaciones_climatologicas.csv`
  Datos por estación: `https://sih.conagua.gob.mx/basedatos/Climas/{CLAVE}.csv`
- **Qué es:** Temperatura media (°C) y precipitación total (mm/año) por estado/año.
- **Cómo se obtuvo:** `scripts/descargar_clima_sih.py` descargó estaciones convencionales
  por estado (hasta 4 útiles por estado), agregó datos diarios → anual por estación →
  promedio por estado. Crudo: `datos/clima_estatal.csv` (todos los años).
- **Limpio:** `datos/clima_estatal_2014_2019.csv` (ventana, limpio, imputado).

### 3.3 Aire
- **Fuente oficial:** SINAICA / INECC. API: `https://sinaica.inecc.gob.mx/pags/datGrafs.php`
  (formato POST replicado del paquete R `rsinaica`).
- **Qué es:** Promedio anual de PM10 (µg/m³) por estado/año.
- **Cómo se obtuvo:** `scripts/descargar_aire_sinaica.py` descargó datos horarios de PM10
  por estación (catálogo `scripts/stations_sinaica.csv`), limpió y agregó a promedio
  anual por estado. Crudo: `datos/aire_estatal.csv`.
- **Limpio:** `datos/aire_estatal_2014_2019.csv`.
- **El catálogo de estaciones** viene del paquete `rsinaica` (Diego Valle-Jones),
  originalmente de SINAICA vía solicitud de transparencia (INFOMEX 1612100005118).

### 3.4 Población
- **Fuente oficial:** INEGI, Censo de Población y Vivienda 2020.
- **Qué es:** Población total por estado (`datos/1_inegi_poblacion_estatal.csv`).
- **Densidad** = población / superficie del estado (km²). Las superficies están
  codificadas en `scripts/integrar_dataset.py` (verificar contra INEGI si se quiere
  precisión).

---

## 4. El dataset final: `datos/dataset_modelo.csv`

**192 filas** (32 estados × 6 años, 2014–2019) × **10 columnas. Cero nulos.**

| Columna | Tipo | Descripción |
|---|---|---|
| `cve_ent` | int | Clave INEGI del estado (1–32). Llave de unión. |
| `estado` | str | Nombre del estado. |
| `anio` | int | Año (2014–2019). |
| `temp_media` | float | Temperatura media anual (°C). **Predictor.** |
| `precip_total` | float | Precipitación total anual (mm). **Predictor.** |
| `pm10_promedio` | float | PM10 promedio anual (µg/m³). **Predictor (débil, ver §6).** |
| `pobtot` | int | Población total (censo 2020). **Predictor.** |
| `densidad` | float | Densidad poblacional (hab/km²). **Predictor.** |
| `incidencia_ira` | float | Incidencia de IRA por 100k. **Origen del target — NO usar como predictor (fuga).** |
| `riesgo` | int | **VARIABLE OBJETIVO** (0/1). |

**Predictores a usar en el modelo:** `temp_media`, `precip_total`, `pm10_promedio`,
`pobtot`, `densidad`.
**Target:** `riesgo`.
**Excluir del modelo:** `cve_ent`, `estado`, `anio` (identificadores) e `incidencia_ira` (fuga).

Para reproducir el dataset desde los crudos: `python scripts/integrar_dataset.py`.

---

## 5. Decisiones de diseño (y su justificación)

1. **Ventana temporal 2014–2019.** Se excluyó 2020 en adelante por dos motivos que
   coinciden: (a) la pandemia distorsiona los casos de IRA (los confinamientos
   desplomaron el registro en 2020–2021, no por menos contaminación sino por menos
   consultas/contagios); (b) las estaciones de clima del SIH dejan de reportar después
   de ~2020. 2014–2019 es donde las 4 fuentes tienen datos y sin distorsión COVID.
   **No metas 2020–2024 al modelo.**

2. **Target por la mediana nacional.** `riesgo = 1` si la incidencia del estado-año
   supera la mediana de las 192 observaciones. Da clases balanceadas (96/96), más
   estables con pocas filas. (Alternativa: percentil 75 para "detectar casos graves",
   cambiando `UMBRAL_PERCENTIL` en `integrar_dataset.py`.)

3. **No usar incidencias por grupo de edad como predictores.** Son componentes de la
   incidencia general de la que sale el target → sería **fuga de información (data
   leakage)**. Por eso `dataset_modelo.csv` no las incluye.

4. **Densidad como predictor estático.** La población es del censo 2020; se usa como
   valor fijo por estado (la densidad cambia poco en 6 años). El target ya es una tasa
   por 100k, así que la población no se necesita para el target, solo como predictor.

5. **Imputación de huecos.** Los faltantes se rellenaron con el promedio del propio
   estado; los estados sin ningún dato (caso del aire) con el promedio nacional. Valores
   fuera de rango físico se trataron como faltantes antes de imputar.

---

## 6. Advertencias importantes (documentar en el reporte)

- **PM10 está 55% imputado.** Solo 45% de las celdas tienen PM10 medido; 10 estados no
  tienen ninguna estación con PM10 usable en 2014–2019 (su valor es el promedio
  nacional, una constante). Esto se debe a que el monitoreo en México está concentrado
  en zonas metropolitanas. **Consecuencia: PM10 será un predictor débil.** Esto es un
  *hallazgo* válido para discutir, no un error a esconder. Para el dashboard, usa
  `aire_estatal_2014_2019.csv` con la columna `pm10_promedio_imp` para mostrar SOLO los
  22 estados con dato medido en la "comparación de contaminantes".
- **Clima:** temperatura ~12% imputada, precipitación ~9%. Aceptable.
- **Expectativa de métricas:** con 5 predictores (uno muy imputado) y 192 filas, es
  probable que las métricas sean modestas. Lo importante es el pipeline correcto y la
  interpretación, no un modelo perfecto. **No "ajustes" los datos para inflar métricas.**
- **Pocas filas (192):** usa validación adecuada (train/test split estratificado o
  validación cruzada). Cuidado con sobreajuste, sobre todo en Random Forest/XGBoost.

---

## 7. Lo que falta construir (especificación)

### Bloque A — Notebook de modelado
1. **EDA:** distribuciones de predictores, matriz de correlación, tendencia de la
   incidencia por año/estado, balance del target, conteo de imputados.
2. **Ingeniería de características (lo que falta de la rúbrica):**
   - Variable rezagada: incidencia/predictores del año anterior por estado (`groupby` +
     `shift`). Ojo: reduce filas (se pierde 2014) — decide si vale la pena.
   - Promedio móvil: media móvil de 2–3 años por estado.
   - (La densidad y las tasas ya están.)
3. **Modelos (los tres):** Regresión Logística, Random Forest, XGBoost (o Gradient
   Boosting si no hay xgboost). Escalar features para la logística. Split estratificado
   o validación cruzada.
4. **Evaluación:** accuracy, precision, recall, F1, matriz de confusión, AUC-ROC,
   curva ROC, e **importancia de variables** (de RF/XGBoost; coeficientes de la
   logística). Tabla comparativa de los tres modelos.

### Bloque B — Dashboard interactivo
Herramienta sugerida: **Streamlit** o Looker Studio. Debe incluir (rúbrica):
- Mapa de México por estado con nivel de riesgo.
- Serie temporal de casos respiratorios (aquí SÍ puedes usar los 11 años de
  `salud_incidencia_estatal.csv`, no solo 2014–2019).
- Comparación de contaminantes por estado (PM10, solo estados medidos).
- Indicadores: total de casos, tasa por 100k, estado de mayor riesgo, promedio de
  contaminantes.
- Filtros por estado/año.
- Desempeño del modelo: F1, matriz de confusión, comparación de modelos.

### Bloque C — Reporte PDF
Portada, introducción, objetivo, descripción de datasets (usar §3), metodología,
limpieza e integración (usar §5), EDA, modelos, evaluación, capturas del dashboard,
conclusiones, referencias (fuentes oficiales de §3).
**CRÍTICO:** las métricas, matrices y gráficas del reporte deben salir de CORRER de
verdad el notebook sobre `dataset_modelo.csv`. No inventes ni pegues números no
reproducidos.

### Bloque D — Repositorio GitHub
README con instrucciones, notebook/scripts, `datos/` (o muestra), reporte PDF, enlace
al dashboard y al video.

---

## 8. Inventario de archivos en este paquete

```
proyecto_entrega/
├── CONTEXTO_PROYECTO.md            <- este documento
├── datos/
│   ├── dataset_modelo.csv          <- DATASET FINAL para modelar (usa este)
│   ├── salud_incidencia_estatal.csv    <- salud, 11 años (para la serie del dashboard)
│   ├── clima_estatal.csv               <- clima crudo (todos los años)
│   ├── clima_estatal_2014_2019.csv     <- clima limpio/imputado
│   ├── aire_estatal.csv                <- aire crudo (PM10)
│   ├── aire_estatal_2014_2019.csv      <- aire limpio/imputado (con flag de imputación)
│   └── 1_inegi_poblacion_estatal.csv   <- población INEGI 2020
└── scripts/
    ├── integrar_dataset.py         <- reproduce dataset_modelo.csv desde los crudos
    ├── extraer_anuario.py          <- parsea los PDF de la DGE (salud)
    ├── descargar_clima_sih.py      <- descarga clima de CONAGUA SIH
    ├── descargar_aire_sinaica.py   <- descarga aire de SINAICA
    └── stations_sinaica.csv        <- catálogo de estaciones de aire
```

**Punto de partida recomendado:** `datos/dataset_modelo.csv` para el modelado;
`datos/salud_incidencia_estatal.csv` para la serie temporal del dashboard.
