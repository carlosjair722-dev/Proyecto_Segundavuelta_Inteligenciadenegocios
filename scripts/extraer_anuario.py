#!/usr/bin/env python3
"""
extraer_anuario.py
------------------
Convierte los PDF de INCIDENCIA del Anuario de Morbilidad de la DGE
(https://epidemiologia.salud.gob.mx/anuario/html/index.html) en una
tabla limpia, homologada con la clave INEGI (1-32) y lista para integrar.

Cada PDF exportado trae, para un anio y una enfermedad:
  Estado + 11 columnas de grupo de edad + 1 columna de incidencia general.
Este script toma la incidencia general (la ultima columna) como variable
principal, conserva los grupos de edad por si quieres "grupos vulnerables",
y apila todos los PDF que le pases en un solo CSV.

Uso:
    python extraer_anuario.py archivo1.pdf archivo2.pdf ...
    python extraer_anuario.py carpeta_con_pdfs/
    python extraer_anuario.py            # usa la carpeta actual

Salida: salud_incidencia_estatal.csv
"""

import os
import re
import sys
import glob
import unicodedata
import pdfplumber
import pandas as pd

# ----------------------------------------------------------------------
# Mapa de nombre de estado -> clave INEGI (1-32), con alias historicos
# ----------------------------------------------------------------------
_ESTADOS = {
    1: ["aguascalientes"],
    2: ["baja california"],
    3: ["baja california sur"],
    4: ["campeche"],
    5: ["coahuila", "coahuila de zaragoza"],
    6: ["colima"],
    7: ["chiapas"],
    8: ["chihuahua"],
    9: ["ciudad de mexico", "distrito federal", "cdmx"],
    10: ["durango"],
    11: ["guanajuato"],
    12: ["guerrero"],
    13: ["hidalgo"],
    14: ["jalisco"],
    15: ["mexico", "estado de mexico"],
    16: ["michoacan", "michoacan de ocampo"],
    17: ["morelos"],
    18: ["nayarit"],
    19: ["nuevo leon"],
    20: ["oaxaca"],
    21: ["puebla"],
    22: ["queretaro"],
    23: ["quintana roo"],
    24: ["san luis potosi"],
    25: ["sinaloa"],
    26: ["sonora"],
    27: ["tabasco"],
    28: ["tamaulipas"],
    29: ["tlaxcala"],
    30: ["veracruz", "veracruz de ignacio de la llave"],
    31: ["yucatan"],
    32: ["zacatecas"],
}

# nombre normalizado -> clave
_NOMBRE_A_CVE = {}
for cve, nombres in _ESTADOS.items():
    for n in nombres:
        _NOMBRE_A_CVE[n] = cve

COLS_EDAD = ["menor_1", "1_4", "5_9", "10_14", "15_19", "20_24",
             "25_44", "45_49", "50_59", "60_64", "65_mas"]


def _normaliza(texto):
    """minusculas + sin acentos + espacios colapsados."""
    t = unicodedata.normalize("NFKD", texto)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t).strip().lower()


def _detecta_anio(texto):
    m = re.search(r"Estados Unidos Mexicanos\s+(\d{4})", texto)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(19\d{2}|20\d{2})\b", texto)
    return int(m.group(1)) if m else None


def _detecta_enfermedad(texto):
    # primera linea del PDF: "Incidencia de <ENFERMEDAD> (...) por grupos de edad"
    primera = texto.split("\n")[0]
    m = re.search(r"Incidencia de (.+?)\s*\(", primera)
    if m:
        return m.group(1).strip()
    return primera.strip()


def parsear_pdf(ruta):
    """Devuelve un DataFrame con una fila por estado para ese PDF."""
    with pdfplumber.open(ruta) as pdf:
        texto = "\n".join(p.extract_text() or "" for p in pdf.pages)

    anio = _detecta_anio(texto)
    enfermedad = _detecta_enfermedad(texto)

    filas = []
    for linea in texto.split("\n"):
        tokens = linea.split()
        # una fila de datos = nombre (>=1 palabra) + 12 numeros al final
        if len(tokens) < 13:
            continue
        numeros = tokens[-12:]
        try:
            valores = [float(x.replace(",", "")) for x in numeros]
        except ValueError:
            continue  # no son 12 numeros -> no es fila de datos

        nombre = " ".join(tokens[:-12])
        nombre_norm = _normaliza(nombre)
        cve = _NOMBRE_A_CVE.get(nombre_norm)
        if cve is None:
            # ignora TOTAL GLOBAL y cualquier cosa que no sea un estado
            continue

        fila = {
            "anio": anio,
            "enfermedad": enfermedad,
            "cve_ent": cve,
            "estado": nombre,
            "incidencia_general": valores[-1],
        }
        for col, val in zip(COLS_EDAD, valores[:-1]):
            fila[f"inc_{col}"] = val
        filas.append(fila)

    df = pd.DataFrame(filas)
    if len(df) != 32:
        print(f"  [AVISO] {os.path.basename(ruta)}: encontre {len(df)} estados "
              f"(esperaba 32). Revisa el PDF.")
    else:
        print(f"  [OK] {os.path.basename(ruta)}: 32 estados, "
              f"anio={anio}, enfermedad='{enfermedad}'.")
    return df


def main(argv):
    # Resolver lista de PDFs
    if not argv:
        rutas = glob.glob("*.pdf")
    elif len(argv) == 1 and os.path.isdir(argv[0]):
        rutas = glob.glob(os.path.join(argv[0], "*.pdf"))
    else:
        rutas = argv

    rutas = sorted(rutas)
    if not rutas:
        print("No encontre PDFs. Pasa archivos o una carpeta.")
        return

    print(f"Procesando {len(rutas)} PDF(s)...")
    partes = [parsear_pdf(r) for r in rutas]
    partes = [p for p in partes if not p.empty]
    if not partes:
        print("No se pudo extraer nada.")
        return

    df = pd.concat(partes, ignore_index=True)
    df = df.sort_values(["enfermedad", "anio", "cve_ent"]).reset_index(drop=True)

    salida = "salud_incidencia_estatal.csv"
    df.to_csv(salida, index=False, encoding="utf-8")
    print(f"\n[LISTO] {len(df)} filas -> {salida}")
    print(f"  Anios: {sorted(df['anio'].dropna().unique().tolist())}")
    print(f"  Enfermedades: {df['enfermedad'].nunique()}")


if __name__ == "__main__":
    main(sys.argv[1:])
