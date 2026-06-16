#!/usr/bin/env python3
"""
integrar_dataset.py  (v2 - con aire)
------------------------------------
Une las CUATRO fuentes en un solo dataset por estado y anio (ventana 2014-2019),
limpia, imputa huecos y construye la variable objetivo de riesgo.

Entradas crudas (en la misma carpeta):
  - salud_incidencia_estatal.csv     (incidencia IRA por estado/anio -> TARGET)
  - clima_estatal.csv                (temp_media, precip_total por estado/anio)
  - aire_estatal.csv                 (pm10_promedio por estado/anio)
  - 1_inegi_poblacion_estatal.csv    (POBTOT por estado, censo 2020)

Salida:
  - dataset_modelo.csv

Decisiones de diseno:
  * Ventana 2014-2019 (las 4 fuentes tienen datos; sin distorsion COVID).
  * Limpieza por rango fisico: temp en [5,32] C, PM10 >= 5 ug/m3 (fuera -> faltante).
  * Imputacion de huecos: promedio del propio estado; si un estado no tiene
    NINGUN dato (caso del aire en 10 estados), se usa el promedio nacional.
    Las columnas *_imp marcan que celda fue imputada (para reportarlo).
  * Predictores: temp_media, precip_total, pm10_promedio, pobtot, densidad.
    NO se usan las incidencias por edad (serian fuga del target).
  * Target 'riesgo': 1 si la incidencia supera la MEDIANA nacional, 0 si no.
"""

import pandas as pd
import numpy as np

UMBRAL_PERCENTIL = 50
ANIOS = range(2014, 2020)

SUPERFICIE_KM2 = {
    1: 5616, 2: 71450, 3: 73909, 4: 57507, 5: 151563, 6: 5627, 7: 73311,
    8: 247455, 9: 1485, 10: 123451, 11: 30607, 12: 63596, 13: 20813, 14: 78588,
    15: 22357, 16: 58643, 17: 4879, 18: 27815, 19: 64156, 20: 93757, 21: 34290,
    22: 11699, 23: 42361, 24: 60983, 25: 57377, 26: 179503, 27: 24731, 28: 80175,
    29: 3997, 30: 71826, 31: 39612, 32: 75416,
}

GRID = pd.MultiIndex.from_product([range(1, 33), ANIOS],
                                  names=["cve_ent", "anio"]).to_frame(index=False)


def imputar(df, col, rango=None):
    """Marca fuera de rango como NaN, imputa por estado y luego por media nacional."""
    if rango:
        lo, hi = rango
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    df[col + "_imp"] = df[col].isna()
    df[col] = df[col].fillna(df.groupby("cve_ent")[col].transform("mean"))
    df[col] = df[col].fillna(df[col].mean())   # estados sin ningun dato
    return df


def main():
    # ---- SALUD (target source) ----
    salud = pd.read_csv("salud_incidencia_estatal.csv")
    salud = salud[salud["anio"].isin(ANIOS)][["cve_ent", "estado", "anio", "incidencia_general"]]
    salud = salud.rename(columns={"incidencia_general": "incidencia_ira"})

    # ---- CLIMA (limpiar + imputar) ----
    clima = pd.read_csv("clima_estatal.csv")
    clima = GRID.merge(clima[["cve_ent", "anio", "temp_media", "precip_total"]],
                       on=["cve_ent", "anio"], how="left")
    clima = imputar(clima, "temp_media", rango=(5, 32))
    clima = imputar(clima, "precip_total", rango=(0, 4500))

    # ---- AIRE (limpiar + imputar) ----
    aire = pd.read_csv("aire_estatal.csv")
    aire = GRID.merge(aire[["cve_ent", "anio", "pm10_promedio"]],
                      on=["cve_ent", "anio"], how="left")
    aire = imputar(aire, "pm10_promedio", rango=(5, 600))

    # ---- POBLACION + densidad ----
    pob = pd.read_csv("1_inegi_poblacion_estatal.csv").rename(
        columns={"ENTIDAD": "cve_ent", "POBTOT": "pobtot"})[["cve_ent", "pobtot"]]
    pob["densidad"] = (pob["pobtot"] / pob["cve_ent"].map(SUPERFICIE_KM2)).round(2)

    # ---- INTEGRACION ----
    df = (salud
          .merge(clima, on=["cve_ent", "anio"], how="inner")
          .merge(aire, on=["cve_ent", "anio"], how="left")
          .merge(pob, on="cve_ent", how="left"))

    # ---- TARGET ----
    umbral = np.percentile(df["incidencia_ira"], UMBRAL_PERCENTIL)
    df["riesgo"] = (df["incidencia_ira"] > umbral).astype(int)

    # ---- guardar ----
    df = df.sort_values(["cve_ent", "anio"]).reset_index(drop=True)
    cols = ["cve_ent", "estado", "anio",
            "temp_media", "precip_total", "pm10_promedio", "pobtot", "densidad",
            "incidencia_ira", "riesgo"]
    df[cols].to_csv("dataset_modelo.csv", index=False, encoding="utf-8")

    print(f"dataset_modelo.csv -> {len(df)} filas, {len(cols)} columnas, nulos: {df[cols].isnull().sum().sum()}")
    print(f"Umbral riesgo (mediana): {umbral:.0f} por 100k")
    print(f"Balance: riesgo=1 -> {df['riesgo'].sum()}, riesgo=0 -> {(df['riesgo']==0).sum()}")
    print("\nNivel de imputacion por variable:")
    for c, flag in [("temp_media","temp_media_imp"),("precip_total","precip_total_imp"),
                    ("pm10_promedio","pm10_promedio_imp")]:
        print(f"  {c:16s}: {df[flag].sum():3d}/{len(df)} imputadas ({100*df[flag].sum()/len(df):.0f}%)")
    print("\nMuestra:")
    print(df[cols].head(6).to_string(index=False))


if __name__ == "__main__":
    main()
