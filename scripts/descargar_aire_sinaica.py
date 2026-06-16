#!/usr/bin/env python3
"""
descargar_aire_sinaica.py
-------------------------
Arma el panel de calidad del aire (PM10) por ESTADO y ANIO desde SINAICA.

Como funciona SINAICA:
  * Los datos son POR HORA, estacion por estacion.
  * Se piden con un POST a https://sinaica.inecc.gob.mx/pags/datGrafs.php
    (formato sacado del paquete rsinaica). Maximo 2 anios por peticion.
  * La respuesta es HTML con un "var dat = [...]" que contiene los datos.

Este script:
  1. Lee el catalogo stations_sinaica.csv (incluido) -> estacion, estado, etc.
  2. Selecciona estaciones por estado (state_code 1-32), priorizando las mas antiguas.
  3. Baja PM10 en 3 tramos (2014-15, 2016-17, 2018-19), CACHEANDO cada respuesta.
  4. Limpia (negativos y extremos fuera) y agrega a promedio anual por estacion,
     exigiendo un minimo de horas con dato.
  5. Promedia las estaciones de cada estado -> aire_estatal.csv (cve_ent x anio x pm10).

Reanudable: si se corta, vuelve a correrlo; retoma desde la cache.
Persistencia en Colab: pon CACHE_DIR en tu Drive (ver abajo) para no perder avance.

Requiere: stations_sinaica.csv en la misma carpeta.
Uso:  !python descargar_aire_sinaica.py
"""

import os
import re
import json
import time
import requests
import urllib3
import numpy as np
import pandas as pd
from requests.adapters import HTTPAdapter
try:
    from urllib3.util.retry import Retry
except Exception:
    from requests.packages.urllib3.util.retry import Retry

urllib3.disable_warnings()

# ====================== CONFIGURACION ======================
PARAMETRO = "PM10"                 # contaminante a bajar (PM10 es el mejor cubierto)
TIPO_DATOS = ""                    # "" = Crudo, "V" = Validado, "M" = Manual
ESTACIONES_POR_ESTADO = 4          # estaciones a intentar por estado
MIN_HORAS_ANIO = 1500              # min. horas con dato para aceptar el promedio anual
PAUSA_SEG = 1.0
TIMEOUT = (15, 120)
CACHE_DIR = "/content/drive/MyDrive/raw_aire"   # en Colab, en tu Drive
# CACHE_DIR = "raw_aire"          # local (se borra al reiniciar Colab)

URL = "https://sinaica.inecc.gob.mx/pags/datGrafs.php"
HEADERS = {"user-agent": "https://github.com/diegovalle/rsinaica"}
# Tramos de 2 anios que cubren 2014-2019 (rango=6 = 2 anios desde fechaIni)
TRAMOS = ["2014-01-01", "2016-01-01", "2018-01-01"]
ANIO_INI, ANIO_FIN = 2014, 2019


def crear_sesion():
    s = requests.Session()
    retry = Retry(total=3, connect=3, read=3, backoff_factor=2,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["POST", "GET"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update(HEADERS)
    return s


def seleccionar_estaciones():
    st = pd.read_csv("stations_sinaica.csv")
    st = st[st["state_code"].between(1, 32)].copy()
    st["cve_ent"] = st["state_code"].astype(int)
    # priorizar estaciones mas antiguas (mas probable que tengan 2014-2019)
    st["anio_ini"] = pd.to_numeric(st.get("year_started"), errors="coerce")
    st = st.sort_values(["cve_ent", "anio_ini"], na_position="last")
    sel = st.groupby("cve_ent", group_keys=False).head(ESTACIONES_POR_ESTADO)
    print(f"  Catalogo: {len(st)} estaciones en estados 1-32; "
          f"seleccionadas {len(sel)} (hasta {ESTACIONES_POR_ESTADO} por estado).")
    return sel[["station_id", "station_name", "cve_ent"]].reset_index(drop=True)


def descargar_tramo(s, station_id, fecha_ini, mostrar=False):
    """Baja (o lee de cache) un tramo de 2 anios para una estacion. Devuelve texto."""
    ruta = os.path.join(CACHE_DIR, f"{station_id}_{fecha_ini}.txt")
    if os.path.exists(ruta) and os.path.getsize(ruta) > 0:
        return open(ruta, encoding="utf-8", errors="replace").read()
    fd = {"estacionId": station_id, "param": PARAMETRO, "fechaIni": fecha_ini,
          "rango": 6, "tipoDatos": TIPO_DATOS, "datoBase": 1}
    try:
        r = s.post(URL, data=fd, timeout=TIMEOUT, verify=False)
        if r.status_code != 200:
            return None
        texto = r.text
        if mostrar:
            print("  (muestra de la respuesta cruda, primeros 400 chars:)")
            print("   ", texto[:400].replace("\n", " "))
        open(ruta, "w", encoding="utf-8").write(texto)
        time.sleep(PAUSA_SEG)
        return texto
    except Exception:
        return None


def parsear_respuesta(html):
    m = re.search(r"var\s+dat\s*=\s*(\[.*?\]);", html, re.DOTALL)
    if not m:
        return pd.DataFrame(columns=["date", "value"])
    try:
        arr = json.loads(m.group(1))
    except Exception:
        return pd.DataFrame(columns=["date", "value"])
    rows = []
    for obj in arr:
        if isinstance(obj, dict):
            vals = [v for k, v in obj.items() if k != "bandO"]
        else:
            vals = list(obj)
        if len(vals) >= 5:
            rows.append({"date": vals[1], "value": vals[3]})  # fecha, valor
    df = pd.DataFrame(rows)
    if not df.empty:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    s = crear_sesion()
    sel = seleccionar_estaciones()

    print("\n=== FASE DESCARGA (reanudable) ===")
    registros = []
    primera = True
    n = len(sel)
    for i, fila in enumerate(sel.itertuples(index=False), 1):
        sid, cve = fila.station_id, fila.cve_ent
        partes = []
        for fecha in TRAMOS:
            texto = descargar_tramo(s, sid, fecha, mostrar=primera)
            primera = False
            if texto:
                partes.append(parsear_respuesta(texto))
        if not partes:
            continue
        df = pd.concat(partes, ignore_index=True)
        if df.empty:
            continue
        # limpieza
        df["anio"] = df["date"].astype(str).str[:4]
        df = df[df["anio"].str.match(r"^\d{4}$")]
        df["anio"] = df["anio"].astype(int)
        df = df[(df["anio"] >= ANIO_INI) & (df["anio"] <= ANIO_FIN)]
        df.loc[df["value"] < 0, "value"] = np.nan
        df.loc[df["value"] > 600, "value"] = np.nan   # extremos PM10 fuera
        # promedio anual por estacion, con minimo de horas
        for anio, g in df.groupby("anio"):
            horas = g["value"].notna().sum()
            if horas >= MIN_HORAS_ANIO:
                registros.append({"cve_ent": cve, "anio": anio,
                                  "pm10": g["value"].mean(), "station_id": sid})
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} estaciones procesadas")

    if not registros:
        print("\nNo se obtuvieron datos. Revisa la muestra de respuesta de arriba "
              "(quiza el formato del 'var dat' cambio) o la conexion.")
        return

    est = pd.DataFrame(registros)
    panel = (est.groupby(["cve_ent", "anio"])
                .agg(pm10_promedio=("pm10", "mean"),
                     n_estaciones=("station_id", "nunique")).reset_index())
    panel["pm10_promedio"] = panel["pm10_promedio"].round(2)
    panel.to_csv("aire_estatal.csv", index=False, encoding="utf-8")

    print(f"\n[LISTO] {len(panel)} filas estado-anio -> aire_estatal.csv")
    estados = sorted(panel["cve_ent"].unique())
    print(f"  Estados con dato de PM10: {len(estados)} -> {estados}")
    print(f"  Rango PM10: {panel['pm10_promedio'].min():.1f} a {panel['pm10_promedio'].max():.1f} ug/m3")


if __name__ == "__main__":
    main()
