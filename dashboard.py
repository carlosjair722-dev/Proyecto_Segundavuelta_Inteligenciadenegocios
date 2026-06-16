#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dashboard Interactivo - Riesgo de Enfermedades Respiratorias en Mexico
======================================================================
Ejecutar: python -m streamlit run dashboard.py
"""

import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

# ============================================================
# CONFIGURACION DE PAGINA
# ============================================================
st.set_page_config(
    page_title="Riesgo Respiratorio Mexico",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS PERSONALIZADO
# ============================================================
st.markdown("""
<style>
    /* Tema oscuro premium */
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        transition: transform 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00d4ff;
        margin: 0.3rem 0;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #a0a0b0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .kpi-value-danger { color: #ff6b6b; }
    .kpi-value-success { color: #51cf66; }
    .kpi-value-warning { color: #ffd43b; }

    /* Section headers */
    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #e0e0e0;
        border-bottom: 2px solid #00d4ff;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a35 100%);
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CARGA DE DATOS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datos")
RES_DIR = os.path.join(BASE_DIR, "resultados")
MOD_DIR = os.path.join(BASE_DIR, "modelos")


@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(DATA_DIR, "dataset_modelo.csv"))
    # Homologar nombre: Distrito Federal -> Ciudad de Mexico
    df["estado_geo"] = df["estado"].replace({
        "Distrito Federal": "Ciudad de M\u00e9xico"
    })
    return df


@st.cache_data
def load_salud():
    return pd.read_csv(os.path.join(DATA_DIR, "salud_incidencia_estatal.csv"))


@st.cache_data
def load_aire():
    return pd.read_csv(os.path.join(DATA_DIR, "aire_estatal_2014_2019.csv"))


@st.cache_data
def load_geojson():
    with open(os.path.join(DATA_DIR, "mexico_states.geojson"), "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_metricas():
    return pd.read_csv(os.path.join(RES_DIR, "metricas_modelos.csv"))


@st.cache_data
def load_cv():
    return pd.read_csv(os.path.join(RES_DIR, "validacion_cruzada.csv"))


def load_modelos():
    models = {}
    for name, fname in [("Regresion Logistica", "logistic.joblib"),
                         ("Random Forest", "rf.joblib"),
                         ("XGBoost", "xgb.joblib")]:
        path = os.path.join(MOD_DIR, fname)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    scaler_path = os.path.join(MOD_DIR, "scaler.joblib")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    features_path = os.path.join(MOD_DIR, "feature_names.joblib")
    features = joblib.load(features_path) if os.path.exists(features_path) else None
    return models, scaler, features


# Cargar datos
df = load_data()
df_salud = load_salud()
df_aire = load_aire()
geojson = load_geojson()

# Mapeo estado dataset -> estado geojson
ESTADO_MAP = {
    "Distrito Federal": "Ciudad de M\u00e9xico",
    "Ciudad de M\u00e9xico": "Ciudad de M\u00e9xico",
    "M\u00e9xico": "M\u00e9xico",
    "Michoac\u00e1n": "Michoac\u00e1n",
    "Nuevo Le\u00f3n": "Nuevo Le\u00f3n",
    "Quer\u00e9taro": "Quer\u00e9taro",
    "San Luis Potos\u00ed": "San Luis Potos\u00ed",
    "Yucat\u00e1n": "Yucat\u00e1n",
}

# Aplicar mapeo
df["estado_mapa"] = df["estado"].map(lambda x: ESTADO_MAP.get(x, x))

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("# Dashboard")
    st.markdown("### Riesgo Respiratorio")
    st.markdown("**M\u00e9xico 2014-2019**")
    st.markdown("---")

    # Filtro de a\u00f1o
    anio_sel = st.select_slider(
        "Seleccionar a\u00f1o",
        options=sorted(df["anio"].unique()),
        value=2019
    )

    # Filtro de estados
    estados_list = sorted(df["estado_mapa"].unique())
    estados_sel = st.multiselect(
        "Filtrar estados",
        options=estados_list,
        default=estados_list,
        help="Selecciona los estados a visualizar"
    )

    st.markdown("---")
    st.markdown("### Fuentes de datos")
    st.markdown("""
    - **Salud:** DGE/SUIVE
    - **Clima:** CONAGUA/SIH
    - **Aire:** SINAICA/INECC
    - **Poblaci\u00f3n:** INEGI 2020
    """)
    st.markdown("---")
    st.caption("Proyecto de an\u00e1lisis predictivo")

# Filtrar datos
df_filtered = df[(df["anio"] == anio_sel) & (df["estado_mapa"].isin(estados_sel))]

# ============================================================
# TABS PRINCIPALES
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Panorama General",
    "Series Temporales",
    "Calidad del Aire",
    "Modelo Predictivo"
])

# ============================================================
# TAB 1: PANORAMA GENERAL
# ============================================================
with tab1:
    st.markdown(f'<div class="section-header">Panorama General - {anio_sel}</div>',
                unsafe_allow_html=True)

    # KPIs
    col1, col2, col3, col4 = st.columns(4)

    n_riesgo_alto = df_filtered[df_filtered["riesgo"] == 1].shape[0]
    promedio_incidencia = df_filtered["incidencia_ira"].mean()
    promedio_pm10 = df_filtered["pm10_promedio"].mean()
    if len(df_filtered) > 0:
        estado_max = df_filtered.loc[df_filtered["incidencia_ira"].idxmax(), "estado_mapa"]
    else:
        estado_max = "N/A"

    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Estados Riesgo Alto</div>
            <div class="kpi-value kpi-value-danger">{n_riesgo_alto}</div>
            <div class="kpi-label">de {len(df_filtered)} estados</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Incidencia Promedio</div>
            <div class="kpi-value">{promedio_incidencia:,.0f}</div>
            <div class="kpi-label">por 100,000 hab.</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">PM10 Promedio</div>
            <div class="kpi-value kpi-value-warning">{promedio_pm10:.1f}</div>
            <div class="kpi-label">\u00b5g/m\u00b3</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Mayor Riesgo</div>
            <div class="kpi-value kpi-value-danger" style="font-size:1.2rem">{estado_max}</div>
            <div class="kpi-label">estado</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Mapa
    col_map, col_bar = st.columns([3, 2])

    with col_map:
        st.markdown("#### Mapa de Riesgo por Estado")

        # Preparar datos para el mapa
        df_map = df_filtered.copy()
        df_map["riesgo_label"] = df_map["riesgo"].map({0: "Bajo/Moderado", 1: "Alto"})

        fig_map = px.choropleth(
            df_map,
            geojson=geojson,
            locations="estado_mapa",
            featureidkey="properties.name",
            color="riesgo",
            color_continuous_scale=["#2ecc71", "#e74c3c"],
            range_color=[0, 1],
            hover_name="estado_mapa",
            hover_data={
                "incidencia_ira": ":.0f",
                "pm10_promedio": ":.1f",
                "temp_media": ":.1f",
                "riesgo": True,
                "estado_mapa": False,
            },
            labels={
                "incidencia_ira": "Incidencia IRA",
                "pm10_promedio": "PM10",
                "temp_media": "Temp. Media",
                "riesgo": "Riesgo",
            },
        )
        fig_map.update_geos(
            fitbounds="locations",
            visible=False,
            bgcolor="rgba(0,0,0,0)",
        )
        fig_map.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            height=450,
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_bar:
        st.markdown("#### Incidencia por Estado")
        df_bar = df_filtered.sort_values("incidencia_ira", ascending=True)

        colors = ["#e74c3c" if r == 1 else "#2ecc71" for r in df_bar["riesgo"]]

        fig_bar = go.Figure(go.Bar(
            x=df_bar["incidencia_ira"],
            y=df_bar["estado_mapa"],
            orientation="h",
            marker_color=colors,
            text=df_bar["incidencia_ira"].round(0).astype(int),
            textposition="outside",
            textfont=dict(size=9),
        ))
        fig_bar.update_layout(
            xaxis_title="Incidencia por 100,000 hab.",
            yaxis_title="",
            height=450,
            margin=dict(l=0, r=50, t=10, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=10),
            yaxis=dict(tickfont=dict(size=8)),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Tabla resumen
    with st.expander("Ver datos completos del a\u00f1o seleccionado"):
        st.dataframe(
            df_filtered[["estado_mapa", "temp_media", "precip_total",
                         "pm10_promedio", "densidad", "incidencia_ira", "riesgo"]]
            .rename(columns={
                "estado_mapa": "Estado",
                "temp_media": "Temp. Media (\u00b0C)",
                "precip_total": "Precip. Total (mm)",
                "pm10_promedio": "PM10 (\u00b5g/m\u00b3)",
                "densidad": "Densidad (hab/km\u00b2)",
                "incidencia_ira": "Incidencia IRA",
                "riesgo": "Riesgo",
            })
            .sort_values("Incidencia IRA", ascending=False)
            .reset_index(drop=True),
            use_container_width=True,
            height=400,
        )

# ============================================================
# TAB 2: SERIES TEMPORALES
# ============================================================
with tab2:
    st.markdown('<div class="section-header">Series Temporales de Incidencia IRA</div>',
                unsafe_allow_html=True)

    st.info("**Nota:** Esta secci\u00f3n usa datos de 2014-2024 (11 a\u00f1os). "
            "El periodo 2020+ est\u00e1 afectado por la pandemia COVID-19.")

    # Selector de estados para la serie
    col_sel, col_info = st.columns([3, 1])
    with col_sel:
        # Homologar nombres en salud
        df_salud_copy = df_salud.copy()
        df_salud_copy["estado_plot"] = df_salud_copy["estado"].replace({
            "Distrito Federal": "Ciudad de M\u00e9xico"
        })

        estados_serie = st.multiselect(
            "Seleccionar estados para comparar",
            options=sorted(df_salud_copy["estado_plot"].unique()),
            default=["Zacatecas", "Aguascalientes", "Ciudad de M\u00e9xico", "Chiapas"],
            key="serie_estados"
        )

    with col_info:
        st.metric("Periodo", "2014-2024")
        st.metric("Estados disponibles", f"{df_salud_copy['estado_plot'].nunique()}")

    if estados_serie:
        df_serie = df_salud_copy[df_salud_copy["estado_plot"].isin(estados_serie)]

        fig_serie = px.line(
            df_serie,
            x="anio",
            y="incidencia_general",
            color="estado_plot",
            markers=True,
            labels={
                "anio": "A\u00f1o",
                "incidencia_general": "Incidencia por 100,000 hab.",
                "estado_plot": "Estado"
            },
            title="Incidencia de IRA por Estado",
        )

        # Anotacion COVID
        fig_serie.add_vrect(
            x0=2019.5, x1=2024.5,
            fillcolor="rgba(255,0,0,0.08)",
            layer="below",
            line_width=0,
            annotation_text="Periodo COVID",
            annotation_position="top left",
            annotation_font_size=11,
            annotation_font_color="red",
        )

        fig_serie.update_layout(
            height=500,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(dtick=1, gridcolor="rgba(128,128,128,0.2)"),
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2),
        )
        st.plotly_chart(fig_serie, use_container_width=True)

    # Tendencia nacional
    st.markdown("#### Tendencia Nacional (Promedio de todos los estados)")
    df_nacional = df_salud_copy.groupby("anio")["incidencia_general"].agg(
        ["mean", "std", "min", "max"]
    ).reset_index()

    fig_nacional = go.Figure()
    fig_nacional.add_trace(go.Scatter(
        x=df_nacional["anio"], y=df_nacional["max"],
        mode="lines", line=dict(width=0), showlegend=False,
    ))
    fig_nacional.add_trace(go.Scatter(
        x=df_nacional["anio"], y=df_nacional["min"],
        mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(0,212,255,0.1)", showlegend=False,
    ))
    fig_nacional.add_trace(go.Scatter(
        x=df_nacional["anio"], y=df_nacional["mean"],
        mode="lines+markers",
        line=dict(color="#00d4ff", width=3),
        marker=dict(size=8),
        name="Promedio Nacional",
    ))

    fig_nacional.add_vrect(
        x0=2019.5, x1=2024.5,
        fillcolor="rgba(255,0,0,0.08)",
        layer="below", line_width=0,
    )

    fig_nacional.update_layout(
        height=400,
        xaxis_title="A\u00f1o",
        yaxis_title="Incidencia por 100,000 hab.",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(dtick=1, gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
    )
    st.plotly_chart(fig_nacional, use_container_width=True)

# ============================================================
# TAB 3: CALIDAD DEL AIRE
# ============================================================
with tab3:
    st.markdown('<div class="section-header">Calidad del Aire - PM10</div>',
                unsafe_allow_html=True)

    st.warning("**Nota:** Solo 22 de 32 estados tienen estaciones con datos de PM10 medidos. "
               "Los 10 estados restantes usan el promedio nacional como imputaci\u00f3n. "
               "Aqu\u00ed se muestran **solo los estados con datos reales**.")

    # Filtrar solo estados medidos
    aire_medido = df_aire.copy()
    aire_medido["pm10_imputado_bool"] = aire_medido["pm10_imputado"].astype(str).str.strip().str.lower() == "true"

    # Estados que tienen al menos un dato medido
    estados_con_dato = aire_medido.groupby("cve_ent")["pm10_imputado_bool"].apply(
        lambda x: not x.all()
    )
    cves_medidos = estados_con_dato[estados_con_dato].index.tolist()

    # Mapear cve_ent a nombre de estado
    cve_to_estado = df[["cve_ent", "estado_mapa"]].drop_duplicates().set_index("cve_ent")["estado_mapa"].to_dict()

    # Filtrar datos medidos
    aire_real = aire_medido[
        (aire_medido["cve_ent"].isin(cves_medidos)) &
        (~aire_medido["pm10_imputado_bool"])
    ].copy()
    aire_real["estado"] = aire_real["cve_ent"].map(cve_to_estado)

    col_a1, col_a2 = st.columns([3, 2])

    with col_a1:
        st.markdown("#### PM10 promedio anual por estado (datos reales)")

        # Promedio por estado
        pm10_estado = aire_real.groupby("estado")["pm10_promedio"].mean().sort_values(ascending=True)

        colors_pm10 = []
        for v in pm10_estado.values:
            if v > 60:
                colors_pm10.append("#e74c3c")
            elif v > 45:
                colors_pm10.append("#f39c12")
            else:
                colors_pm10.append("#2ecc71")

        fig_pm10 = go.Figure(go.Bar(
            x=pm10_estado.values,
            y=pm10_estado.index,
            orientation="h",
            marker_color=colors_pm10,
            text=pm10_estado.values.round(1),
            textposition="outside",
        ))
        fig_pm10.update_layout(
            xaxis_title="PM10 (\u00b5g/m\u00b3)",
            yaxis_title="",
            height=500,
            margin=dict(l=0, r=60, t=10, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
        )
        # Linea de referencia OMS
        fig_pm10.add_vline(x=50, line_dash="dash", line_color="red",
                           annotation_text="Limite OMS (50 \u00b5g/m\u00b3)",
                           annotation_position="top right")
        st.plotly_chart(fig_pm10, use_container_width=True)

    with col_a2:
        st.markdown("#### Evoluci\u00f3n temporal del PM10")

        # Promedio nacional por a\u00f1o (solo datos reales)
        pm10_anual = aire_real.groupby("anio")["pm10_promedio"].mean().reset_index()

        fig_pm10_t = px.line(
            pm10_anual,
            x="anio", y="pm10_promedio",
            markers=True,
            labels={"anio": "A\u00f1o", "pm10_promedio": "PM10 (\u00b5g/m\u00b3)"},
        )
        fig_pm10_t.update_traces(line_color="#00d4ff", line_width=3, marker_size=10)
        fig_pm10_t.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(dtick=1, gridcolor="rgba(128,128,128,0.2)"),
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
        )
        st.plotly_chart(fig_pm10_t, use_container_width=True)

        # Info de cobertura
        st.markdown("#### Cobertura de monitoreo")
        st.markdown(f"""
        | M\u00e9trica | Valor |
        |---------|-------|
        | Estados con datos | **{len(cves_medidos)}** / 32 |
        | Estados sin datos | **{32 - len(cves_medidos)}** |
        | % celdas imputadas | **{aire_medido['pm10_imputado_bool'].mean()*100:.1f}%** |
        | Promedio PM10 nacional | **{aire_real['pm10_promedio'].mean():.1f} \u00b5g/m\u00b3** |
        """)

# ============================================================
# TAB 4: MODELO PREDICTIVO
# ============================================================
with tab4:
    st.markdown('<div class="section-header">Desempe\u00f1o del Modelo Predictivo</div>',
                unsafe_allow_html=True)

    # Cargar metricas
    try:
        df_metricas = load_metricas()
        df_cv_results = load_cv()
        modelos_dict, scaler, feature_names = load_modelos()
    except Exception as e:
        st.error(f"Error cargando resultados del modelo: {e}")
        st.info("Ejecuta primero: `python modelado_riesgo_respiratorio.py`")
        st.stop()

    # Metricas principales
    st.markdown("#### Tabla Comparativa de Modelos (Test Set)")

    # Formatear tabla con colores
    col_m1, col_m2, col_m3 = st.columns(3)

    for i, (_, row) in enumerate(df_metricas.iterrows()):
        col = [col_m1, col_m2, col_m3][i]
        with col:
            color = ["#4C72B0", "#55A868", "#C44E52"][i]
            st.markdown(f"""
            <div class="kpi-card" style="border-left: 4px solid {color}">
                <div class="kpi-label">{row['Modelo']}</div>
                <div class="kpi-value" style="color:{color}">{row['F1-Score']:.3f}</div>
                <div class="kpi-label">F1-Score</div>
                <div style="margin-top:0.5rem; font-size:0.85rem; color:#ccc">
                    Acc: {row['Accuracy']:.3f} | Prec: {row['Precision']:.3f}<br>
                    Rec: {row['Recall']:.3f} | AUC: {row['AUC-ROC']:.3f}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Graficas del modelo
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown("#### Comparaci\u00f3n de M\u00e9tricas")
        metricas_melt = df_metricas.melt(
            id_vars="Modelo",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"],
            var_name="M\u00e9trica", value_name="Valor"
        )
        fig_comp = px.bar(
            metricas_melt,
            x="M\u00e9trica", y="Valor",
            color="Modelo",
            barmode="group",
            color_discrete_sequence=["#4C72B0", "#55A868", "#C44E52"],
            text="Valor",
        )
        fig_comp.update_traces(texttemplate="%{text:.3f}", textposition="outside",
                               textfont_size=9)
        fig_comp.update_layout(
            height=400,
            yaxis_range=[0, 1.1],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_g2:
        st.markdown("#### Curva ROC")
        roc_img = os.path.join(RES_DIR, "curva_roc.png")
        if os.path.exists(roc_img):
            st.image(roc_img, use_container_width=True)
        else:
            st.warning("No se encontr\u00f3 la curva ROC. Ejecuta el modelado primero.")

    # Matrices de confusion e importancia
    col_cm, col_imp = st.columns(2)

    with col_cm:
        st.markdown("#### Matrices de Confusi\u00f3n")
        modelo_cm = st.selectbox(
            "Seleccionar modelo",
            ["Regresion Logistica", "Random Forest", "XGBoost"],
            key="cm_select"
        )
        tag_map = {
            "Regresion Logistica": "lr",
            "Random Forest": "rf",
            "XGBoost": "xgb",
        }
        cm_img = os.path.join(RES_DIR, f"confusion_{tag_map[modelo_cm]}.png")
        if os.path.exists(cm_img):
            st.image(cm_img, use_container_width=True)

    with col_imp:
        st.markdown("#### Importancia de Variables")
        imp_img = os.path.join(RES_DIR, "importancia_variables.png")
        if os.path.exists(imp_img):
            st.image(imp_img, use_container_width=True)

    # Validacion cruzada
    with st.expander("Resultados de Validaci\u00f3n Cruzada (5-fold)"):
        st.dataframe(df_cv_results, use_container_width=True)

    # Predictor interactivo
    st.markdown("---")
    st.markdown("#### Predictor Interactivo de Riesgo")
    st.caption("Ingresa valores de los predictores para obtener una predicci\u00f3n de riesgo")

    col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)

    with col_p1:
        val_temp = st.number_input("Temp. Media (\u00b0C)",
                                    min_value=5.0, max_value=40.0, value=21.0, step=0.5)
    with col_p2:
        val_precip = st.number_input("Precip. Total (mm)",
                                      min_value=0.0, max_value=3000.0, value=800.0, step=50.0)
    with col_p3:
        val_pm10 = st.number_input("PM10 (\u00b5g/m\u00b3)",
                                    min_value=0.0, max_value=100.0, value=42.0, step=1.0)
    with col_p4:
        val_pob = st.number_input("Poblaci\u00f3n",
                                   min_value=500000, max_value=20000000, value=3000000, step=100000)
    with col_p5:
        val_dens = st.number_input("Densidad (hab/km\u00b2)",
                                    min_value=1.0, max_value=7000.0, value=100.0, step=10.0)

    if st.button("Predecir Riesgo", type="primary", use_container_width=True):
        if modelos_dict and scaler and feature_names:
            # Construir features con ingenieria
            raw = {
                "temp_media": val_temp,
                "precip_total": val_precip,
                "pm10_promedio": val_pm10,
                "pobtot": val_pob,
                "densidad": val_dens,
                "temp_media_ma2": val_temp,  # Sin historico, usar el mismo
                "precip_total_ma2": val_precip,
                "log_pobtot": np.log1p(val_pob),
                "log_densidad": np.log1p(val_dens),
                "temp_x_pm10": val_temp * val_pm10,
            }
            X_pred = np.array([[raw[f] for f in feature_names]])

            col_r1, col_r2, col_r3 = st.columns(3)
            for idx_m, (nombre_m, modelo_m) in enumerate(modelos_dict.items()):
                col_r = [col_r1, col_r2, col_r3][idx_m]
                with col_r:
                    if nombre_m == "Regresion Logistica":
                        X_pred_m = scaler.transform(X_pred)
                    else:
                        X_pred_m = X_pred

                    pred = modelo_m.predict(X_pred_m)[0]
                    prob = modelo_m.predict_proba(X_pred_m)[0]

                    riesgo_text = "ALTO" if pred == 1 else "BAJO/MODERADO"
                    riesgo_color = "#e74c3c" if pred == 1 else "#2ecc71"

                    st.markdown(f"""
                    <div class="kpi-card" style="border-top: 4px solid {riesgo_color}">
                        <div class="kpi-label">{nombre_m}</div>
                        <div class="kpi-value" style="color:{riesgo_color}; font-size:1.5rem">
                            {riesgo_text}
                        </div>
                        <div style="font-size:0.9rem; color:#aaa; margin-top:0.3rem">
                            P(bajo): {prob[0]:.1%} | P(alto): {prob[1]:.1%}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.error("Modelos no cargados. Ejecuta primero el script de modelado.")
