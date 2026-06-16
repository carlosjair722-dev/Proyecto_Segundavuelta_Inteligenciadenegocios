#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Modelado de Riesgo de Enfermedades Respiratorias en Mexico
==========================================================
Analisis predictivo con 3 modelos de clasificacion.

Entrada:  datos/dataset_modelo.csv (192 filas x 10 columnas)
Salida:   resultados/*.png, resultados/metricas_modelos.csv
          modelos/*.joblib

Autor: Proyecto Entrega
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend sin GUI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
import joblib

# Intentar importar xgboost; si no esta, usamos GradientBoosting
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except ImportError:
    USE_XGB = False

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "figure.figsize": (10, 6),
})

# ============================================================
# 0. DIRECTORIOS DE SALIDA
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datos")
RES_DIR = os.path.join(BASE_DIR, "resultados")
MOD_DIR = os.path.join(BASE_DIR, "modelos")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(MOD_DIR, exist_ok=True)

# ============================================================
# 1. CARGA DE DATOS
# ============================================================
print("=" * 60)
print("1. CARGA DE DATOS")
print("=" * 60)

df = pd.read_csv(os.path.join(DATA_DIR, "dataset_modelo.csv"))
print(f"   Dimensiones: {df.shape}")
print(f"   Columnas: {list(df.columns)}")
print(f"   Nulos totales: {df.isnull().sum().sum()}")
print(f"\n   Primeras filas:")
print(df.head().to_string(index=False))

# Cargar datos de imputacion de PM10
aire_df = pd.read_csv(os.path.join(DATA_DIR, "aire_estatal_2014_2019.csv"))

# ============================================================
# 2. ANALISIS EXPLORATORIO (EDA)
# ============================================================
print("\n" + "=" * 60)
print("2. ANALISIS EXPLORATORIO (EDA)")
print("=" * 60)

PREDICTORES = ["temp_media", "precip_total", "pm10_promedio", "pobtot", "densidad"]
TARGET = "riesgo"

# 2.1 Estadisticas descriptivas
print("\n--- Estadisticas descriptivas ---")
desc = df[PREDICTORES + ["incidencia_ira"]].describe().round(2)
print(desc.to_string())
desc.to_csv(os.path.join(RES_DIR, "estadisticas_descriptivas.csv"))

# 2.2 Balance del target
print(f"\n--- Balance del target ---")
balance = df[TARGET].value_counts()
print(f"   Riesgo 0 (bajo/moderado): {balance[0]}")
print(f"   Riesgo 1 (alto):          {balance[1]}")
print(f"   Ratio: {balance[1]/balance[0]:.2f}")

# 2.3 Distribuciones de predictores
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, col in enumerate(PREDICTORES):
    ax = axes[i]
    ax.hist(df[col], bins=20, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.set_title(col, fontweight="bold")
    ax.set_ylabel("Frecuencia")
    ax.axvline(df[col].mean(), color="#C44E52", linestyle="--", label=f"Media={df[col].mean():.1f}")
    ax.legend(fontsize=8)
# Balance del target en el ultimo subplot
ax = axes[5]
colors = ["#4C72B0", "#C44E52"]
ax.bar(["Bajo/Moderado\n(0)", "Alto\n(1)"], [balance[0], balance[1]], color=colors, edgecolor="white")
ax.set_title("Balance del Target", fontweight="bold")
ax.set_ylabel("Frecuencia")
for j, v in enumerate([balance[0], balance[1]]):
    ax.text(j, v + 1, str(v), ha="center", fontweight="bold")
plt.suptitle("Distribuciones de Predictores y Balance del Target", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "eda_distribuciones.png"), bbox_inches="tight")
plt.close()
print("   [OK] Guardado: resultados/eda_distribuciones.png")

# 2.4 Matriz de correlacion
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[PREDICTORES + ["incidencia_ira"]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            mask=mask, square=True, ax=ax, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Matriz de Correlacion", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "eda_correlacion.png"), bbox_inches="tight")
plt.close()
print("   [OK] Guardado: resultados/eda_correlacion.png")

# 2.5 Tendencia de incidencia por anio
fig, ax = plt.subplots(figsize=(10, 5))
tendencia = df.groupby("anio")["incidencia_ira"].agg(["mean", "std"])
ax.fill_between(tendencia.index,
                tendencia["mean"] - tendencia["std"],
                tendencia["mean"] + tendencia["std"],
                alpha=0.2, color="#4C72B0")
ax.plot(tendencia.index, tendencia["mean"], "o-", color="#4C72B0",
        linewidth=2, markersize=8, label="Promedio nacional +/- 1 DE")
ax.set_xlabel("Anio")
ax.set_ylabel("Incidencia IRA (por 100,000 hab.)")
ax.set_title("Tendencia de Incidencia de IRA en Mexico (2014-2019)", fontweight="bold")
ax.legend()
ax.set_xticks(range(2014, 2020))
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "eda_tendencia_incidencia.png"), bbox_inches="tight")
plt.close()
print("   [OK] Guardado: resultados/eda_tendencia_incidencia.png")

# 2.6 Boxplots por riesgo
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
for i, col in enumerate(PREDICTORES):
    sns.boxplot(data=df, x=TARGET, y=col, ax=axes[i],
                palette={0: "#4C72B0", 1: "#C44E52"}, hue=TARGET, legend=False)
    axes[i].set_title(col, fontweight="bold")
    axes[i].set_xlabel("Riesgo")
plt.suptitle("Distribucion de Predictores por Nivel de Riesgo", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "eda_boxplots_riesgo.png"), bbox_inches="tight")
plt.close()
print("   [OK] Guardado: resultados/eda_boxplots_riesgo.png")

# 2.7 Conteo de imputacion en PM10
pm10_imp = aire_df["pm10_imputado"].value_counts()
total_pm10 = len(aire_df)
n_imp = pm10_imp.get(True, 0) if True in pm10_imp.index else pm10_imp.get("True", 0)
# Handle string booleans
if n_imp == 0:
    n_imp = aire_df["pm10_imputado"].astype(str).str.strip().str.lower().eq("true").sum()
pct_imp = 100 * n_imp / total_pm10
print(f"\n--- Imputacion de PM10 ---")
print(f"   Total celdas: {total_pm10}")
print(f"   Imputadas:    {n_imp} ({pct_imp:.1f}%)")
print(f"   Medidas:      {total_pm10 - n_imp} ({100 - pct_imp:.1f}%)")

# Contar estados sin dato medido en todo el periodo
estados_sin_pm10 = aire_df.groupby("cve_ent")["pm10_imputado"].apply(
    lambda s: s.astype(str).str.strip().str.lower().eq("true").all()
)
n_estados_sin = estados_sin_pm10.sum()
print(f"   Estados 100% imputados: {n_estados_sin}")

# 2.8 Incidencia por estado (mapa de calor)
fig, ax = plt.subplots(figsize=(14, 8))
pivot = df.pivot_table(index="estado", columns="anio", values="incidencia_ira")
pivot = pivot.sort_values(by=pivot.columns.tolist(), ascending=False)
sns.heatmap(pivot, cmap="YlOrRd", annot=True, fmt=".0f", ax=ax,
            linewidths=0.3, cbar_kws={"label": "Incidencia por 100k"})
ax.set_title("Incidencia de IRA por Estado y Anio", fontsize=14, fontweight="bold")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "eda_heatmap_incidencia.png"), bbox_inches="tight")
plt.close()
print("   [OK] Guardado: resultados/eda_heatmap_incidencia.png")

# ============================================================
# 3. INGENIERIA DE CARACTERISTICAS
# ============================================================
print("\n" + "=" * 60)
print("3. INGENIERIA DE CARACTERISTICAS")
print("=" * 60)

# Trabajar sobre una copia
df_model = df.copy()

# 3.1 Media movil de 2 anios por estado (sin perder filas: min_periods=1)
df_model = df_model.sort_values(["cve_ent", "anio"])
for col in ["temp_media", "precip_total"]:
    df_model[f"{col}_ma2"] = (
        df_model.groupby("cve_ent")[col]
        .transform(lambda x: x.rolling(2, min_periods=1).mean())
    )
print("   [OK] Media movil 2 anios: temp_media_ma2, precip_total_ma2")

# 3.2 Transformaciones logaritmicas
df_model["log_pobtot"] = np.log1p(df_model["pobtot"])
df_model["log_densidad"] = np.log1p(df_model["densidad"])
print("   [OK] Transformaciones log: log_pobtot, log_densidad")

# 3.3 Interaccion temp x pm10
df_model["temp_x_pm10"] = df_model["temp_media"] * df_model["pm10_promedio"]
print("   [OK] Interaccion: temp_x_pm10")

# Definir features finales
FEATURES = [
    "temp_media", "precip_total", "pm10_promedio", "pobtot", "densidad",
    "temp_media_ma2", "precip_total_ma2",
    "log_pobtot", "log_densidad",
    "temp_x_pm10"
]

print(f"\n   Features finales ({len(FEATURES)}): {FEATURES}")
print(f"   Filas: {len(df_model)} (sin perdida)")

X = df_model[FEATURES].values
y = df_model[TARGET].values

# ============================================================
# 4. DIVISION TRAIN/TEST
# ============================================================
print("\n" + "=" * 60)
print("4. DIVISION TRAIN/TEST")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Train: {X_train.shape[0]} muestras")
print(f"   Test:  {X_test.shape[0]} muestras")
print(f"   Balance train - 0: {(y_train == 0).sum()}, 1: {(y_train == 1).sum()}")
print(f"   Balance test  - 0: {(y_test == 0).sum()}, 1: {(y_test == 1).sum()}")

# Escalar para la regresion logistica (y se aplica a todos para consistencia)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# Guardar scaler
joblib.dump(scaler, os.path.join(MOD_DIR, "scaler.joblib"))
# Guardar nombres de features
joblib.dump(FEATURES, os.path.join(MOD_DIR, "feature_names.joblib"))

# ============================================================
# 5. ENTRENAMIENTO DE MODELOS
# ============================================================
print("\n" + "=" * 60)
print("5. ENTRENAMIENTO DE MODELOS")
print("=" * 60)

modelos = {}

# 5.1 Regresion Logistica
print("\n--- 5.1 Regresion Logistica ---")
lr = LogisticRegression(
    C=1.0, penalty="l2", solver="lbfgs", max_iter=1000, random_state=42
)
lr.fit(X_train_sc, y_train)
modelos["Regresion Logistica"] = ("lr", lr, X_train_sc, X_test_sc)
joblib.dump(lr, os.path.join(MOD_DIR, "logistic.joblib"))
print("   [OK] Entrenado y guardado")

# 5.2 Random Forest
print("\n--- 5.2 Random Forest ---")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=5, min_samples_leaf=5,
    random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
modelos["Random Forest"] = ("rf", rf, X_train, X_test)
joblib.dump(rf, os.path.join(MOD_DIR, "rf.joblib"))
print("   [OK] Entrenado y guardado")

# 5.3 XGBoost / GradientBoosting
print("\n--- 5.3 XGBoost ---")
if USE_XGB:
    xgb = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric="logloss",
        use_label_encoder=False
    )
    xgb.fit(X_train, y_train)
    modelos["XGBoost"] = ("xgb", xgb, X_train, X_test)
    joblib.dump(xgb, os.path.join(MOD_DIR, "xgb.joblib"))
    print("   [OK] XGBoost entrenado y guardado")
else:
    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
    gb.fit(X_train, y_train)
    modelos["Gradient Boosting"] = ("gb", gb, X_train, X_test)
    joblib.dump(gb, os.path.join(MOD_DIR, "xgb.joblib"))
    print("   [OK] GradientBoosting (alternativa a XGBoost) entrenado y guardado")

# ============================================================
# 6. EVALUACION
# ============================================================
print("\n" + "=" * 60)
print("6. EVALUACION DE MODELOS")
print("=" * 60)

resultados = []
fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
colors_roc = ["#4C72B0", "#55A868", "#C44E52"]

for idx, (nombre, (tag, modelo, Xtr, Xte)) in enumerate(modelos.items()):
    print(f"\n--- {nombre} ---")

    y_pred = modelo.predict(Xte)
    y_prob = modelo.predict_proba(Xte)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"   Accuracy:  {acc:.4f}")
    print(f"   Precision: {prec:.4f}")
    print(f"   Recall:    {rec:.4f}")
    print(f"   F1-Score:  {f1:.4f}")
    print(f"   AUC-ROC:   {auc:.4f}")
    print(f"\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Bajo/Mod", "Alto"]))

    resultados.append({
        "Modelo": nombre,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "AUC-ROC": round(auc, 4),
    })

    # Matriz de confusion
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Bajo/Mod", "Alto"])
    disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
    ax_cm.set_title(f"Matriz de Confusion - {nombre}", fontweight="bold")
    plt.tight_layout()
    fig_cm.savefig(os.path.join(RES_DIR, f"confusion_{tag}.png"), bbox_inches="tight")
    plt.close(fig_cm)
    print(f"   [OK] Guardado: resultados/confusion_{tag}.png")

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax_roc.plot(fpr, tpr, color=colors_roc[idx], linewidth=2,
                label=f"{nombre} (AUC={auc:.3f})")

# Curva ROC combinada
ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
ax_roc.set_xlabel("Tasa de Falsos Positivos (FPR)")
ax_roc.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
ax_roc.set_title("Curvas ROC - Comparacion de Modelos", fontweight="bold")
ax_roc.legend(loc="lower right")
ax_roc.grid(alpha=0.3)
plt.tight_layout()
fig_roc.savefig(os.path.join(RES_DIR, "curva_roc.png"), bbox_inches="tight")
plt.close(fig_roc)
print("\n   [OK] Guardado: resultados/curva_roc.png")

# Tabla comparativa
df_res = pd.DataFrame(resultados)
df_res.to_csv(os.path.join(RES_DIR, "metricas_modelos.csv"), index=False)
print("\n--- Tabla Comparativa ---")
print(df_res.to_string(index=False))
print("   [OK] Guardado: resultados/metricas_modelos.csv")

# ============================================================
# 7. IMPORTANCIA DE VARIABLES
# ============================================================
print("\n" + "=" * 60)
print("7. IMPORTANCIA DE VARIABLES")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 7.1 Coeficientes de Regresion Logistica
coefs = pd.Series(lr.coef_[0], index=FEATURES).sort_values()
axes[0].barh(coefs.index, coefs.values, color="#4C72B0", edgecolor="white")
axes[0].set_title("Reg. Logistica\n(Coeficientes)", fontweight="bold")
axes[0].axvline(0, color="black", linewidth=0.8)

# 7.2 Importancia Random Forest
imp_rf = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
axes[1].barh(imp_rf.index, imp_rf.values, color="#55A868", edgecolor="white")
axes[1].set_title("Random Forest\n(Importancia)", fontweight="bold")

# 7.3 Importancia XGBoost/GB
tercero = list(modelos.keys())[-1]
tag_3, modelo_3, _, _ = modelos[tercero]
imp_xgb = pd.Series(modelo_3.feature_importances_, index=FEATURES).sort_values()
axes[2].barh(imp_xgb.index, imp_xgb.values, color="#C44E52", edgecolor="white")
axes[2].set_title(f"{tercero}\n(Importancia)", fontweight="bold")

plt.suptitle("Importancia de Variables por Modelo", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(RES_DIR, "importancia_variables.png"), bbox_inches="tight")
plt.close()
print("   [OK] Guardado: resultados/importancia_variables.png")

# ============================================================
# 8. VALIDACION CRUZADA
# ============================================================
print("\n" + "=" * 60)
print("8. VALIDACION CRUZADA (5-fold estratificada)")
print("=" * 60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

cv_results = []
for nombre, (tag, modelo, Xtr_full, _) in modelos.items():
    # Usar datos escalados para logistica, originales para el resto
    if tag == "lr":
        X_cv = scaler.fit_transform(X)
    else:
        X_cv = X

    scores = cross_validate(modelo, X_cv, y, cv=cv, scoring=scoring)
    row = {"Modelo": nombre}
    for s in scoring:
        key = f"test_{s}"
        row[f"CV_{s}_mean"] = round(scores[key].mean(), 4)
        row[f"CV_{s}_std"] = round(scores[key].std(), 4)
    cv_results.append(row)

    print(f"\n   {nombre}:")
    for s in scoring:
        key = f"test_{s}"
        print(f"      {s}: {scores[key].mean():.4f} +/- {scores[key].std():.4f}")

df_cv = pd.DataFrame(cv_results)
df_cv.to_csv(os.path.join(RES_DIR, "validacion_cruzada.csv"), index=False)
print("\n   [OK] Guardado: resultados/validacion_cruzada.csv")

# ============================================================
# 9. RESUMEN FINAL
# ============================================================
print("\n" + "=" * 60)
print("9. RESUMEN FINAL")
print("=" * 60)
print(f"\n   Archivos generados en resultados/:")
for f in sorted(os.listdir(RES_DIR)):
    fpath = os.path.join(RES_DIR, f)
    size = os.path.getsize(fpath)
    print(f"      {f} ({size:,} bytes)")

print(f"\n   Modelos guardados en modelos/:")
for f in sorted(os.listdir(MOD_DIR)):
    fpath = os.path.join(MOD_DIR, f)
    size = os.path.getsize(fpath)
    print(f"      {f} ({size:,} bytes)")

print("\n   Modelado completado exitosamente.")
print("=" * 60)
