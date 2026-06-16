#!/usr/bin/env python3
"""
descargar_clima_sih.py  (v3 - REANUDABLE + TOPE POR ESTADO)
-----------------------------------------------------------
Arma el panel de clima por ESTADO y ANIO desde el SIH de CONAGUA.

Novedades v3:
  * DESCARGA INTELIGENTE: baja estacion por estacion y se DETIENE en cuanto un
    estado junta suficientes estaciones utiles (con datos en la ventana). Los
    estados ya cubiertos paran rapido; solo los flojos siguen intentando.
  * CACHE LOCAL reanudable + reintentos con backoff (igual que antes).
  * PERSISTENCIA: pon CACHE_DIR en tu Google Drive para no perder el avance si
    Colab se reinicia (ver instrucciones abajo).

Para persistir en Drive (RECOMENDADO en Colab), antes de correr esto:
    from google.colab import drive
    drive.mount('/content/drive')
y deja CACHE_DIR = "/content/drive/MyDrive/raw_clima"  (ya viene asi abajo).

Uso:
    !python descargar_clima_sih.py
Si se corta, vuelve a correrlo: retoma desde donde quedo.
"""

import os
import io
import re
import time
import unicodedata
import requests
from requests.adapters import HTTPAdapter
try:
    from urllib3.util.retry import Retry
except Exception:
    from requests.packages.urllib3.util.retry import Retry
import numpy as np
import pandas as pd

# ====================== CONFIGURACION ======================
ANIO_INI = 2014
ANIO_FIN = 2024
ESTACIONES_MAX_POR_ESTADO = 15     # tope de intentos por estado
ESTACIONES_UTILES_OBJETIVO = 4     # deja de bajar un estado al llegar a esto
MIN_DIAS_TEMP = 300
MIN_DIAS_PRECIP = 300
PAUSA_SEG = 1.0
TIMEOUT = (15, 180)

# Carpeta de cache. En Colab, apuntala a tu Drive para que sobreviva reinicios:
CACHE_DIR = "/content/drive/MyDrive/raw_clima"
# Si NO montas Drive, usa una carpeta local (se borra al reiniciar Colab):
# CACHE_DIR = "raw_clima"

URL_CATALOGO = "https://sih.conagua.gob.mx/basedatos/Climas/0_Catalogo_de_estaciones_climatologicas.csv"
URL_ESTACION = "https://sih.conagua.gob.mx/basedatos/Climas/{clave}.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (proyecto-academico)"}

_ESTADOS = {
    1: ["aguascalientes"], 2: ["baja california"], 3: ["baja california sur"],
    4: ["campeche"], 5: ["coahuila", "coahuila de zaragoza"], 6: ["colima"],
    7: ["chiapas"], 8: ["chihuahua"], 9: ["ciudad de mexico", "distrito federal", "cdmx"],
    10: ["durango"], 11: ["guanajuato"], 12: ["guerrero"], 13: ["hidalgo"],
    14: ["jalisco"], 15: ["mexico", "estado de mexico"], 16: ["michoacan", "michoacan de ocampo"],
    17: ["morelos"], 18: ["nayarit"], 19: ["nuevo leon"], 20: ["oaxaca"],
    21: ["puebla"], 22: ["queretaro"], 23: ["quintana roo"], 24: ["san luis potosi"],
    25: ["sinaloa"], 26: ["sonora"], 27: ["tabasco"], 28: ["tamaulipas"],
    29: ["tlaxcala"], 30: ["veracruz", "veracruz de ignacio de la llave"],
    31: ["yucatan"], 32: ["zacatecas"],
}
_NOMBRE_A_CVE = {n: cve for cve, nombres in _ESTADOS.items() for n in nombres}


def norm(texto):
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t).strip().lower()


def crear_sesion():
    s = requests.Session()
    retry = Retry(total=4, connect=4, read=4, backoff_factor=2,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update(HEADERS)
    return s


def descargar_catalogo(s):
    ruta = os.path.join(CACHE_DIR, "_catalogo.csv")
    if os.path.exists(ruta) and os.path.getsize(ruta) > 1000:
        print("Catalogo en cache.")
        contenido = open(ruta, "rb").read()
    else:
        print("Descargando catalogo de estaciones...")
        r = s.get(URL_CATALOGO, timeout=TIMEOUT); r.raise_for_status()
        contenido = r.content
        open(ruta, "wb").write(contenido)
    cat = pd.read_csv(io.StringIO(contenido.decode("latin-1")))
    cat.columns = [c.strip() for c in cat.columns]
    ren = {}
    for c in cat.columns:
        cl = norm(c)
        if cl.startswith("clave"): ren[c] = "clave"
        elif cl == "estado": ren[c] = "estado"
    cat = cat.rename(columns=ren)
    cat["clave"] = cat["clave"].astype(str).str.strip()
    cat["cve_ent"] = cat["estado"].map(lambda e: _NOMBRE_A_CVE.get(norm(e)))
    print(f"  {len(cat)} estaciones; {cat['cve_ent'].notna().sum()} mapeadas.")
    return cat


def candidatos_por_estado(cat):
    conv = cat["clave"].str.match(r"^C\d{5}$", na=False)
    c = cat[conv & cat["cve_ent"].notna()]
    d = {}
    for cve, g in c.groupby("cve_ent"):
        d[int(cve)] = g["clave"].head(ESTACIONES_MAX_POR_ESTADO).tolist()
    return d


def descargar_estacion(s, clave):
    ruta = os.path.join(CACHE_DIR, f"{clave}.csv")
    if os.path.exists(ruta) and os.path.getsize(ruta) > 0:
        return "cache"
    try:
        with s.get(URL_ESTACION.format(clave=clave), timeout=TIMEOUT, stream=True) as r:
            if r.status_code != 200:
                return "fail"
            tmp = ruta + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk: f.write(chunk)
            os.replace(tmp, ruta)
        return "ok"
    except Exception:
        return "fail"


def parsear_diario(texto, mostrar=False):
    # Fecha(YYYY/MM/DD), Precipitacion, Temperatura Media, Temp Maxima, Temp Minima, Evaporacion
    lineas = texto.splitlines()
    if mostrar:
        print("  (muestra de las primeras lineas de un CSV diario:)")
        for l in lineas[:10]:
            print("    |", l)
    filas = []
    for l in lineas:
        p = [x.strip() for x in l.split(",")]
        if len(p) < 6:
            continue
        m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", p[0])
        if not m:
            continue
        def num(x):
            x = x.strip().upper()
            if x in ("", "-", "NULO", "NA", "NAN"):
                return np.nan
            try: return float(x)
            except ValueError: return np.nan
        filas.append((int(m.group(1)), num(p[2]), num(p[1])))  # anio, temp_media, precip
    return pd.DataFrame(filas, columns=["anio", "temp_media_dia", "precip"])


def agregar_estacion(df):
    df = df[(df["anio"] >= ANIO_INI) & (df["anio"] <= ANIO_FIN)]
    out = []
    for anio, g in df.groupby("anio"):
        dt = g["temp_media_dia"].notna().sum(); dp = g["precip"].notna().sum()
        out.append({"anio": anio,
                    "temp_media": g["temp_media_dia"].mean() if dt >= MIN_DIAS_TEMP else np.nan,
                    "precip_total": g["precip"].sum() if dp >= MIN_DIAS_PRECIP else np.nan})
    return pd.DataFrame(out)


def estacion_util(clave):
    """True si la estacion (en cache) aporta algun dato en la ventana."""
    ruta = os.path.join(CACHE_DIR, f"{clave}.csv")
    try:
        diario = parsear_diario(open(ruta, encoding="latin-1").read())
    except Exception:
        return False
    if diario.empty:
        return False
    agg = agregar_estacion(diario)
    return bool(agg[["temp_media", "precip_total"]].notna().any().any())


def fase_descarga(s, candidatos):
    print("\n=== FASE DESCARGA (reanudable, tope por estado) ===")
    for cve in sorted(candidatos):
        utiles = intentos = 0
        for clave in candidatos[cve]:
            if utiles >= ESTACIONES_UTILES_OBJETIVO:
                break
            estado = descargar_estacion(s, clave)
            intentos += 1
            if estado in ("ok", "cache") and estacion_util(clave):
                utiles += 1
            if estado == "ok":
                time.sleep(PAUSA_SEG)
        print(f"  Estado {cve:>2}: {utiles} estaciones utiles ({intentos} intentadas)")


def fase_procesado(cat):
    print("\n=== FASE PROCESADO ===")
    mapa = dict(zip(cat["clave"], cat["cve_ent"]))
    registros = []
    archivos = [f for f in os.listdir(CACHE_DIR) if f.endswith(".csv") and not f.startswith("_")]
    print(f"  Procesando {len(archivos)} archivos en cache...")
    primera = True
    for f in archivos:
        cve = mapa.get(f[:-4])
        if cve is None or pd.isna(cve):
            continue
        try:
            diario = parsear_diario(open(os.path.join(CACHE_DIR, f), encoding="latin-1").read(),
                                    mostrar=primera)
            primera = False
            if diario.empty:
                continue
            agg = agregar_estacion(diario); agg["cve_ent"] = int(cve)
            registros.append(agg)
        except Exception as e:
            print(f"    [error {f}]: {e}")
    if not registros:
        print("  Nada procesable todavia.")
        return
    est = pd.concat(registros, ignore_index=True)
    panel = (est.groupby(["cve_ent", "anio"])
                .agg(temp_media=("temp_media", "mean"), precip_total=("precip_total", "mean"),
                     n_temp=("temp_media", lambda x: x.notna().sum()),
                     n_precip=("precip_total", lambda x: x.notna().sum())).reset_index())
    panel[["temp_media", "precip_total"]] = panel[["temp_media", "precip_total"]].round(2)
    panel.to_csv("clima_estatal.csv", index=False, encoding="utf-8")
    print(f"  [LISTO] {len(panel)} filas estado-anio -> clima_estatal.csv")
    print(f"  Estados presentes: {panel['cve_ent'].nunique()}/32 | "
          f"con temp: {panel['temp_media'].notna().sum()} | con precip: {panel['precip_total'].notna().sum()}")
    faltan = sorted(set(range(1, 33)) - set(panel["cve_ent"].unique()))
    if faltan:
        print(f"  [AVISO] Estados sin dato: {faltan}")


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    s = crear_sesion()
    cat = descargar_catalogo(s)
    candidatos = candidatos_por_estado(cat)
    fase_descarga(s, candidatos)
    fase_procesado(cat)


if __name__ == "__main__":
    main()
