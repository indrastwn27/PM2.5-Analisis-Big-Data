import json
import os
import textwrap
from typing import Optional
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Kubu Raya EWS — Prediksi PM2.5 H+1",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(html_str: str) -> None:
    """Render HTML/CSS tanpa indentasi agar parser Markdown Streamlit tidak menganggapnya code block."""
    clean = "\n".join(line.strip() for line in html_str.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


# ==============================================================================
# CUSTOM CSS — HIGH-CONTRAST & ADAPTIF (AMAN DI DARK MODE MAUPUN LIGHT MODE)
# ==============================================================================
render_html(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 58%, #0F766E 100%);
        border-radius: 16px;
        padding: 26px 30px;
        margin-bottom: 1.35rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #E2E8F0 !important;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
        border: 1px solid rgba(255, 255, 255, 0.22);
    }
    .hero-title {
        color: #FFFFFF !important;
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 8px 0;
    }
    .hero-sub {
        color: #CBD5E1 !important;
        font-size: 0.96rem;
        line-height: 1.5;
        margin: 0;
    }
    .kpi-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 14px;
        padding: 16px 18px;
        height: 100%;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    .kpi-label {
        color: var(--text-color);
        opacity: 0.74;
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 6px;
    }
    .kpi-value {
        color: var(--text-color);
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.15;
    }
    .kpi-sub {
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.82rem;
        margin-top: 6px;
    }
    .pred-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.07);
    }
    .pred-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }
    .pred-model-name {
        color: var(--text-color);
        font-size: 0.90rem;
        font-weight: 700;
        opacity: 0.88;
    }
    .pred-badge {
        display: inline-block;
        color: #FFFFFF !important;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 4px 11px;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }
    .pred-main-label {
        color: var(--text-color);
        font-size: 1.32rem;
        font-weight: 800;
        margin: 4px 0 6px 0;
        line-height: 1.25;
    }
    .pred-meta {
        color: var(--text-color);
        opacity: 0.82;
        font-size: 0.86rem;
        margin-top: 4px;
    }
    .conf-bar-track {
        width: 100%;
        height: 8px;
        background: rgba(128, 128, 128, 0.24);
        border-radius: 999px;
        margin-top: 10px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .callout-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 12px;
        padding: 15px 18px;
        margin: 10px 0 14px 0;
        color: var(--text-color);
        line-height: 1.55;
        font-size: 0.94rem;
    }
    .callout-title {
        font-weight: 700;
        font-size: 0.98rem;
        margin-bottom: 4px;
        color: var(--text-color);
    }
    .section-title {
        color: var(--text-color);
        font-size: 1.12rem;
        font-weight: 700;
        margin: 14px 0 8px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
    }
    .legend-item {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 7px 10px;
        border-radius: 10px;
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.20);
        margin-bottom: 7px;
        color: var(--text-color);
        font-size: 0.84rem;
    }
    .legend-dot {
        width: 12px;
        height: 12px;
        border-radius: 4px;
        flex-shrink: 0;
    }
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        padding: 10px 16px !important;
        border-radius: 8px 8px 0 0 !important;
    }
    </style>
    """
)

# ==============================================================================
# KONSTANTA PATH & METADATA KATEGORI
# ==============================================================================
EXCEL_PATH = "data/Dataset_Kubu_Raya_PM25_H1_Normalized.xlsx"
WEATHER_CSV = "data/open-meteo-0.25S109.50E7m.csv"
AQICN_CSV = "data/supadio-air-quality.csv"
XGB_PATH = "models/xgb_model.pkl"
MLP_PATH = "models/mlp_model.pkl"
SCALER_PATH = "models/scaler.pkl"
META_PATH = "models/metadata.json"

START_DATE = "2022-01-01"
END_DATE = "2026-12-06"

WEATHER_FEATURES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "sunshine_duration",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
]
FEATURES = WEATHER_FEATURES + ["pm25_hari_ini"]

FEATURE_LABELS = {
    "temperature_2m_mean": "Suhu Rata-rata (°C)",
    "temperature_2m_max": "Suhu Maksimum (°C)",
    "temperature_2m_min": "Suhu Minimum (°C)",
    "wind_speed_10m_max": "Kecepatan Angin Maks (km/jam)",
    "wind_direction_10m_dominant": "Arah Angin Dominan (°)",
    "sunshine_duration": "Durasi Penyinaran Matahari (detik)",
    "precipitation_sum": "Total Curah Hujan (mm)",
    "relative_humidity_2m_mean": "Kelembapan Relatif Rata-rata (%)",
    "wind_speed_10m_mean": "Kecepatan Angin Rata-rata (km/jam)",
    "pm25_hari_ini": "Indeks PM2.5 Hari Ini (AQI)",
}

CLASS_NAMES = [
    "Baik",
    "Sedang",
    "Tidak Sehat",
    "Sangat Tidak Sehat / Berbahaya",
]

CLASS_META = {
    0: {
        "label": "Baik",
        "short": "Baik",
        "range": "0 – 50 AQI",
        "badge_bg": "#15803D",
        "accent": "#22C55E",
        "mitigasi": "Kualitas udara sangat baik. Aktivitas luar ruangan aman dilakukan oleh seluruh kelompok masyarakat.",
    },
    1: {
        "label": "Sedang",
        "short": "Sedang",
        "range": "51 – 100 AQI",
        "badge_bg": "#B45309",
        "accent": "#F59E0B",
        "mitigasi": "Kualitas udara masih dapat diterima. Kelompok sensitif (penderita asma atau gangguan pernapasan) disarankan mulai membatasi aktivitas berat di luar ruangan.",
    },
    2: {
        "label": "Tidak Sehat",
        "short": "Tidak Sehat",
        "range": "101 – 200 AQI",
        "badge_bg": "#C2410C",
        "accent": "#F97316",
        "mitigasi": "Gunakan masker medis/KN95 saat beraktivitas di luar, kurangi olahraga/aktivitas fisik berat di ruang terbuka, dan tutup ventilasi jika bau asap mulai tercium.",
    },
    3: {
        "label": "Sangat Tidak Sehat / Berbahaya",
        "short": "Sgt Tdk Sehat",
        "range": "> 200 AQI",
        "badge_bg": "#B91C1C",
        "accent": "#EF4444",
        "mitigasi": "PERINGATAN DINI KABUT ASAP: Hindari aktivitas luar ruangan, gunakan masker N95/KN95 apabila terpaksa keluar, aktifkan air purifier, dan pantau ketat anak-anak serta lansia.",
    },
}

MODEL_COLORS = {
    "Persistence (Baseline)": "#64748B",
    "Persistence": "#64748B",
    "XGBoost (Prediksi H+1)": "#2563EB",
    "XGBoost": "#2563EB",
    "MLP (Prediksi H+1)": "#10B981",
    "MLP": "#10B981",
}


def aqi_to_class(val: float) -> int:
    if val <= 50:
        return 0
    elif val <= 100:
        return 1
    elif val <= 200:
        return 2
    return 3


def style_plotly(fig, height: int = 380):
    """Menyelaraskan seluruh grafik Plotly agar kontras & transparan di Light maupun Dark Mode."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=48, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.22)", zeroline=False)
    return fig


# ==============================================================================
# PEMUATAN DATA & ARTEFAK MODEL
# ==============================================================================
def _load_from_raw_csv() -> Optional[pd.DataFrame]:
    if not (os.path.exists(WEATHER_CSV) and os.path.exists(AQICN_CSV)):
        return None
    header_row = 0
    with open(WEATHER_CSV, "r", encoding="utf-8", errors="ignore") as f:
        for i in range(10):
            line = f.readline()
            if not line:
                break
            if "temperature_2m_mean" in line or line.lower().startswith("time,"):
                header_row = i
                break
    df_w = pd.read_csv(WEATHER_CSV, skiprows=header_row)
    df_w.columns = [c.strip().split(" (")[0] for c in df_w.columns]
    date_col = "time" if "time" in df_w.columns else df_w.columns[0]
    df_w = df_w.rename(columns={date_col: "tanggal"})
    df_w["tanggal"] = pd.to_datetime(df_w["tanggal"])
    for col in WEATHER_FEATURES:
        df_w[col] = pd.to_numeric(df_w[col], errors="coerce")
    df_w = df_w[["tanggal"] + WEATHER_FEATURES].dropna().drop_duplicates(subset=["tanggal"])

    df_a = pd.read_csv(AQICN_CSV)
    df_a.columns = [c.strip().lower() for c in df_a.columns]
    df_a = df_a.rename(columns={"date": "tanggal", "pm25": "pm25_hari_ini"})
    df_a["tanggal"] = pd.to_datetime(df_a["tanggal"])
    df_a["pm25_hari_ini"] = pd.to_numeric(df_a["pm25_hari_ini"], errors="coerce")
    df_a = df_a[["tanggal", "pm25_hari_ini"]].dropna().drop_duplicates(subset=["tanggal"])

    df_w = df_w[(df_w["tanggal"] >= START_DATE) & (df_w["tanggal"] <= END_DATE)]
    df_a = df_a[(df_a["tanggal"] >= START_DATE) & (df_a["tanggal"] <= END_DATE)]
    df_m = pd.merge(df_w, df_a, on="tanggal", how="inner").sort_values(by="tanggal").reset_index(drop=True)
    df_m["pm25_besok"] = df_m["pm25_hari_ini"].shift(-1)
    df_m["selisih"] = (df_m["tanggal"].shift(-1) - df_m["tanggal"]).dt.days
    df_out = pd.DataFrame(df_m[df_m["selisih"] == 1]).copy().reset_index(drop=True)
    df_out["Label_Hari_Ini"] = df_out["pm25_hari_ini"].apply(aqi_to_class)
    df_out["Kategori_Besok_H1"] = df_out["pm25_besok"].apply(aqi_to_class)
    df_out["tahun"] = df_out["tanggal"].dt.year
    return df_out


@st.cache_data(show_spinner=False)
def load_dataset() -> Optional[pd.DataFrame]:
    if os.path.exists(EXCEL_PATH):
        df_xl = pd.read_excel(EXCEL_PATH, sheet_name="Dataset_Asli")
        df_xl["tanggal"] = pd.to_datetime(df_xl["tanggal"])
        if "Label_Hari_Ini" not in df_xl.columns:
            df_xl["Label_Hari_Ini"] = df_xl["pm25_hari_ini"].apply(aqi_to_class)
        if "Kategori_Besok_H1" not in df_xl.columns:
            df_xl["Kategori_Besok_H1"] = df_xl["pm25_besok"].apply(aqi_to_class)
        df_xl["tahun"] = df_xl["tanggal"].dt.year
        return df_xl.sort_values(by="tanggal").reset_index(drop=True)
    return _load_from_raw_csv()


@st.cache_resource(show_spinner="Memuat model dan metrik evaluasi...")
def load_artifacts():
    if all(os.path.exists(p) for p in [XGB_PATH, MLP_PATH, SCALER_PATH, META_PATH]):
        xgb_m = joblib.load(XGB_PATH)
        mlp_m = joblib.load(MLP_PATH)
        sc = joblib.load(SCALER_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta_obj = json.load(f)
        return xgb_m, mlp_m, sc, meta_obj
    return None, None, None, None


# ==============================================================================
# KOMPONEN UI KARTU KONTRAS TINGGI
# ==============================================================================
def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "#2563EB") -> None:
    render_html(f"""
        <div class="kpi-card" style="border-top: 4px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
    """)


def render_prediction_card(model_title: str, model_tag: str, cls_idx: int, confidence: Optional[float] = None) -> None:
    info = CLASS_META[cls_idx]
    if confidence is not None:
        pct = confidence * 100
        conf_block = f"""
            <div class="pred-meta">Keyakinan Prediksi: <b>{pct:.1f}%</b></div>
            <div class="conf-bar-track">
                <div class="conf-bar-fill" style="width:{min(pct, 100):.1f}%; background:{info['accent']};"></div>
            </div>
        """
    else:
        conf_block = """
            <div class="pred-meta">Acuan Deterministik: <b>H+1 = Kategori Hari Ini</b></div>
            <div class="conf-bar-track">
                <div class="conf-bar-fill" style="width:100%; background:#64748B;"></div>
            </div>
        """

    render_html(f"""
        <div class="pred-card" style="border-top: 5px solid {info['accent']};">
            <div class="pred-header">
                <span class="pred-model-name">{model_title}</span>
                <span class="pred-badge" style="background:{info['badge_bg']};">{info['short']}</span>
            </div>
            <div class="pred-main-label">{info['label']}</div>
            <div class="pred-meta">Rentang Indeks: <b>{info['range']}</b> · {model_tag}</div>
            {conf_block}
        </div>
    """)


def render_callout(title: str, body: str, accent: str = "#2563EB") -> None:
    render_html(f"""
        <div class="callout-box" style="border-left: 5px solid {accent};">
            <div class="callout-title">{title}</div>
            <div>{body}</div>
        </div>
    """)


# ==============================================================================
# INISIALISASI DATA & MODEL
# ==============================================================================
df = load_dataset()
xgb_model, mlp_model, scaler, meta = load_artifacts()

render_html("""
    <div class="hero-banner">
        <div class="hero-badge">Sistem Peringatan Dini Kabut Asap · Kab. Kubu Raya</div>
        <div class="hero-title">🌫️ Kubu Raya EWS — Prediksi Keparahan PM2.5 (H+1)</div>
        <div class="hero-sub">
            Dashboard Evaluasi & Simulasi Perbandingan Algoritma <b>Extreme Gradient Boosting (XGBoost)</b>
            dan <b>Multi-Layer Perceptron (MLP)</b> terhadap Baseline Persistence (Data Stasiun Supadio & Open-Meteo 2022–2026).
        </div>
    </div>
""")

if xgb_model is None or mlp_model is None or scaler is None or meta is None:
    st.error(
        "Artefak model (`models/xgb_model.pkl`, `models/mlp_model.pkl`, `models/scaler.pkl`, `models/metadata.json`) "
        "belum ditemukan. Jalankan notebook `Eksperimen_XGBoost_vs_MLP_PM25_KubuRaya.ipynb` terlebih dahulu."
    )
    st.stop()

ds_info = meta["dataset_info"]

# ==============================================================================
# SIDEBAR RAPI & KONTRAS TINGGI
# ==============================================================================
with st.sidebar:
    st.markdown("### ℹ️ Ringkasan Penelitian")
    render_html(f"""
        - **Lokasi:** Kubu Raya (Stasiun Supadio)
        - **Periode:** `{ds_info['periode']}`
        - **Sampel Valid (H→H+1):** **{ds_info['n_samples_total']:,} hari**
        - **Split 80:20:** {ds_info['n_train_split']:,} latih / {ds_info['n_test_split']:,} uji
        - **Sumber:** Open-Meteo & AQICN
    """)

    st.divider()
    st.markdown("### ⚙️ Arsitektur Model")
    with st.expander("XGBoost (`XGBClassifier`)", expanded=True):
        st.markdown(textwrap.dedent("""
            - `n_estimators = 120`, `max_depth = 3`
            - `learning_rate = 0.05`
            - `subsample = 0.8`, `colsample_bytree = 0.8`
            - `eval_metric = mlogloss`
        """))
    with st.expander("MLP (`MLPClassifier`)", expanded=True):
        st.markdown(textwrap.dedent(f"""
            - Hidden layers: `(64, 32)`, aktivasi `ReLU`
            - Optimizer: `Adam`, L2 `alpha = 0.01`
            - Konvergensi: iterasi ke-**{ds_info['mlp_n_iter']}** / 3.000
        """))

    st.divider()
    st.markdown("### 🎨 Legenda 4 Kategori PM2.5")
    for k, cm in CLASS_META.items():
        render_html(f"""
            <div class="legend-item">
                <span class="legend-dot" style="background:{cm['accent']};"></span>
                <div><b>Kelas {k} — {cm['label']}</b><br><span style="opacity:0.75;">{cm['range']}</span></div>
            </div>
        """)

# ==============================================================================
# NAVIGASI 5 TAB UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔮 Simulasi Prediksi H+1",
    "📊 Eksplorasi & Korelasi",
    "🎯 Evaluasi Split 80:20",
    "⏳ Kronologis 2026 & CV 5×3",
    "🌦️ Feature Importance",
])

# ------------------------------------------------------------------------------
# TAB 1: SIMULASI PREDIKSI H+1
# ------------------------------------------------------------------------------
with tab1:
    render_html('<div class="section-title">1. Pilih Metode Masukan Data Hari Ini (Hari H)</div>')
    mode = st.radio(
        "Mode Input",
        [
            "Mode Mudah (Bahasa Sehari-hari)",
            "Mode Pilih Tanggal Historis",
            "Mode Lanjutan (10 Parameter Teknis)",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    if df is not None:
        med = {f: float(df[f].median()) for f in FEATURES}
        q25 = {f: float(df[f].quantile(0.25)) for f in FEATURES}
        q75 = {f: float(df[f].quantile(0.75)) for f in FEATURES}
        q90 = {f: float(df[f].quantile(0.90)) for f in FEATURES}
    else:
        med = {
            "temperature_2m_mean": 27.0, "temperature_2m_max": 31.5, "temperature_2m_min": 23.5,
            "wind_speed_10m_max": 13.0, "wind_direction_10m_dominant": 180.0,
            "sunshine_duration": 26000.0, "precipitation_sum": 4.0,
            "relative_humidity_2m_mean": 83.0, "wind_speed_10m_mean": 6.5, "pm25_hari_ini": 57.0,
        }
        q25, q75, q90 = med.copy(), med.copy(), med.copy()

    input_dict = med.copy()
    actual_tomorrow_info = None

    with st.container(border=True):
        if mode == "Mode Mudah (Bahasa Sehari-hari)":
            st.caption("Sesuaikan kondisi udara dan cuaca yang dirasakan hari ini; sistem otomatis mengonversinya ke profil meteorologi historis Kubu Raya.")
            c1, c2, c3 = st.columns(3)
            with c1:
                udara_opsi = st.selectbox(
                    "Kondisi Udara / Asap Hari Ini",
                    [
                        "Udara Segar & Cerah (PM2.5 ~35)",
                        "Sedikit Berkabut Tipis (PM2.5 ~75)",
                        "Asap Terasa / Bau Asap (PM2.5 ~145)",
                        "Kabut Asap Pekat (PM2.5 ~260)",
                    ],
                )
            with c2:
                cuaca_opsi = st.selectbox(
                    "Suhu & Kelembapan Hari Ini",
                    ["Sejuk & Lembap", "Normal / Hangat", "Panas Terik & Kering (Kemarau)"],
                    index=1,
                )
            with c3:
                hujan_opsi = st.selectbox(
                    "Curah Hujan Hari Ini",
                    ["Tidak Ada Hujan (0 mm)", "Hujan Ringan (~5 mm)", "Hujan Sedang – Lebat (~25 mm)"],
                )

            pm_map = {
                "Udara Segar & Cerah (PM2.5 ~35)": 35.0,
                "Sedikit Berkabut Tipis (PM2.5 ~75)": 75.0,
                "Asap Terasa / Bau Asap (PM2.5 ~145)": 145.0,
                "Kabut Asap Pekat (PM2.5 ~260)": 260.0,
            }
            input_dict["pm25_hari_ini"] = pm_map[udara_opsi]

            if cuaca_opsi == "Sejuk & Lembap":
                input_dict["temperature_2m_mean"] = q25["temperature_2m_mean"]
                input_dict["temperature_2m_max"] = q25["temperature_2m_max"]
                input_dict["relative_humidity_2m_mean"] = q75["relative_humidity_2m_mean"]
                input_dict["sunshine_duration"] = q25["sunshine_duration"]
            elif cuaca_opsi == "Panas Terik & Kering (Kemarau)":
                input_dict["temperature_2m_mean"] = q90["temperature_2m_mean"]
                input_dict["temperature_2m_max"] = q90["temperature_2m_max"]
                input_dict["relative_humidity_2m_mean"] = q25["relative_humidity_2m_mean"]
                input_dict["sunshine_duration"] = q90["sunshine_duration"]

            rain_map = {
                "Tidak Ada Hujan (0 mm)": 0.0,
                "Hujan Ringan (~5 mm)": 5.0,
                "Hujan Sedang – Lebat (~25 mm)": 25.0,
            }
            input_dict["precipitation_sum"] = rain_map[hujan_opsi]

        elif mode == "Mode Pilih Tanggal Historis":
            if df is None:
                st.warning("Dataset historis tidak tersedia di folder proyek.")
            else:
                col_fy, col_dt, col_info = st.columns([0.9, 1.1, 2.0])
                with col_fy:
                    only_2026 = st.checkbox("Fokus 1 Tahun Terakhir (2026)", value=True)
                df_pick = pd.DataFrame(df[df["tahun"] == 2026]).reset_index(drop=True) if only_2026 else df
                date_options = df_pick["tanggal"].dt.strftime("%Y-%m-%d").tolist()
                peak_idx = int(np.argmax(df_pick["pm25_hari_ini"].to_numpy()))
                with col_dt:
                    sel_date = st.selectbox(
                        "Pilih Tanggal Observasi (Default: Puncak Asap)",
                        options=date_options,
                        index=peak_idx,
                    )
                row = df_pick[df_pick["tanggal"].dt.strftime("%Y-%m-%d") == sel_date].iloc[0]
                for feat in FEATURES:
                    input_dict[feat] = float(row[feat])
                actual_tomorrow_info = (int(row["Kategori_Besok_H1"]), float(row["pm25_besok"]))
                with col_info:
                    p1, p2, p3, p4 = st.columns(4)
                    p1.metric("PM2.5 Hari H", f"{row['pm25_hari_ini']:.0f} AQI")
                    p2.metric("Kelembapan", f"{row['relative_humidity_2m_mean']:.0f}%")
                    p3.metric("Curah Hujan", f"{row['precipitation_sum']:.1f} mm")
                    p4.metric("Suhu Rata-rata", f"{row['temperature_2m_mean']:.1f} °C")

        else:
            st.caption("Masukkan nilai numerik 10 fitur prediktor hari ini (Hari H) untuk pengujian skenario khusus:")
            col_a, col_b = st.columns(2)
            for idx, feat in enumerate(FEATURES):
                target_col = col_a if idx < 5 else col_b
                min_v = float(np.min(df[feat].to_numpy())) if df is not None else 0.0
                max_v = float(np.max(df[feat].to_numpy())) if df is not None else 600.0
                with target_col:
                    input_dict[feat] = st.number_input(
                        FEATURE_LABELS[feat],
                        min_value=float(min(0.0, min_v)),
                        max_value=float(max(max_v * 1.2, 10.0)),
                        value=float(round(med[feat], 2)),
                        step=1.0 if feat in ["pm25_hari_ini", "sunshine_duration", "wind_direction_10m_dominant"] else 0.5,
                    )

    X_in = np.array([[input_dict[f] for f in FEATURES]], dtype=float)
    X_in_scaled = scaler.transform(X_in)

    xgb_proba_in = xgb_model.predict_proba(X_in_scaled)[0]
    mlp_proba_in = mlp_model.predict_proba(X_in_scaled)[0]
    xgb_cls = int(np.argmax(xgb_proba_in))
    mlp_cls = int(np.argmax(mlp_proba_in))
    base_cls = aqi_to_class(input_dict["pm25_hari_ini"])

    render_html('<div class="section-title">2. Hasil Prediksi Kategori PM2.5 Keesokan Hari (H+1)</div>')
    k1, k2, k3 = st.columns(3)
    with k1:
        render_prediction_card("XGBoost", "Ensemble Tree", xgb_cls, float(xgb_proba_in[xgb_cls]))
    with k2:
        render_prediction_card("MLP", "Neural Network", mlp_cls, float(mlp_proba_in[mlp_cls]))
    with k3:
        render_prediction_card("Persistence", "Baseline Acuan", base_cls, None)

    if actual_tomorrow_info is not None:
        act_cls, act_aqi = actual_tomorrow_info
        act_info = CLASS_META[act_cls]
        render_callout(
            "📌 Verifikasi Aktual Keesokan Hari (H+1) pada Dataset",
            f"Nilai observasi aktual besok adalah <b>{act_aqi:.0f} AQI</b> — Kategori: "
            f"<span class='pred-badge' style='background:{act_info['badge_bg']}; margin-left:4px;'>{act_info['label']}</span>",
            accent=act_info["accent"],
        )

    alert_cls = max(xgb_cls, mlp_cls)
    alert_info = CLASS_META[alert_cls]
    render_callout(
        f"🛡️ Rekomendasi Mitigasi Kesehatan — Level {alert_info['label']}",
        alert_info["mitigasi"],
        accent=alert_info["accent"],
    )

    prob_df = pd.DataFrame({
        "Kategori": CLASS_NAMES * 2,
        "Probabilitas (%)": list(xgb_proba_in * 100) + list(mlp_proba_in * 100),
        "Model": ["XGBoost"] * 4 + ["MLP"] * 4,
    })
    fig_prob = px.bar(
        prob_df, x="Kategori", y="Probabilitas (%)", color="Model", barmode="group",
        color_discrete_map={"XGBoost": "#2563EB", "MLP": "#10B981"},
        text_auto=".1f", title="Distribusi Probabilitas Prediksi 4 Kelas (XGBoost vs MLP)",
    )
    fig_prob.update_traces(textposition="outside")
    fig_prob.update_yaxes(range=[0, 112])
    st.plotly_chart(style_plotly(fig_prob, height=360), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: EKSPLORASI DATA & KORELASI
# ------------------------------------------------------------------------------
with tab2:
    render_html('<div class="section-title">Ringkasan Statistik Dataset Kubu Raya (2022–2026)</div>')
    if df is None:
        st.warning("Dataset historis tidak tersedia untuk visualisasi eksplorasi.")
    else:
        peak_pos = int(np.argmax(df["pm25_hari_ini"].to_numpy()))
        peak_val = float(df["pm25_hari_ini"].iloc[peak_pos])
        peak_dt = pd.Timestamp(df["tanggal"].iloc[peak_pos])
        gt100_cnt = int(np.sum(df["pm25_besok"].to_numpy() > 100))
        gt100_pct = float(np.mean(df["pm25_besok"].to_numpy() > 100)) * 100

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Total Sampel Valid", f"{len(df):,} hari", "Pasangan H → H+1 utuh", "#2563EB")
        with c2:
            render_kpi_card("Rata-rata PM2.5", f"{float(np.mean(df['pm25_hari_ini'].to_numpy())):.2f} AQI", f"Median: {float(df['pm25_hari_ini'].median()):.0f} | Std: {float(df['pm25_hari_ini'].std()):.1f}", "#0F766E")
        with c3:
            render_kpi_card("Puncak Kabut Asap", f"{peak_val:.0f} AQI", f"Tercatat {peak_dt.strftime('%d %b %Y')}", "#EF4444")
        with c4:
            render_kpi_card("Hari H+1 > 100 AQI", f"{gt100_cnt} hari", f"{gt100_pct:.2f}% dari total periode", "#F97316")

        st.write("")
        st.markdown("##### Fluktuasi Harian Indeks PM2.5 Stasiun Supadio (2022–2026)")
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=df["tanggal"], y=df["pm25_hari_ini"], mode="lines",
            name="PM2.5 Harian (AQI)", line=dict(color="#3B82F6", width=1.6),
            fill="tozeroy", fillcolor="rgba(59, 130, 246, 0.12)",
        ))
        fig_ts.add_hline(y=100, line_dash="dash", line_color="#F97316", annotation_text="Batas Tidak Sehat (100)")
        fig_ts.add_hline(y=200, line_dash="dash", line_color="#EF4444", annotation_text="Batas Sangat Tidak Sehat (200)")
        fig_ts.update_layout(xaxis_title="Tanggal", yaxis_title="Indeks PM2.5 (AQI)")
        fig_ts = style_plotly(fig_ts, height=380)
        fig_ts.update_layout(margin=dict(l=16, r=16, t=24, b=24))
        st.plotly_chart(fig_ts, use_container_width=True)

        st.write("")
        col_l, col_r = st.columns([1, 1.3])
        with col_l:
            st.markdown("##### Distribusi 4 Kategori PM2.5 (H+1) per Tahun")
            dist_yr = pd.crosstab(df["tahun"], df["Kategori_Besok_H1"]).reset_index()
            dist_yr_melt = dist_yr.melt(id_vars="tahun", var_name="Kelas", value_name="Jumlah Hari")
            dist_yr_melt["Kategori"] = dist_yr_melt["Kelas"].map(lambda k: CLASS_NAMES[int(k)])
            fig_bar_yr = px.bar(
                dist_yr_melt, x="tahun", y="Jumlah Hari", color="Kategori",
                color_discrete_map={
                    "Baik": "#22C55E",
                    "Sedang": "#F59E0B",
                    "Tidak Sehat": "#F97316",
                    "Sangat Tidak Sehat / Berbahaya": "#EF4444",
                },
            )
            fig_bar_yr.update_xaxes(type="category", title="Tahun")
            fig_bar_yr.update_yaxes(title="Jumlah Hari")
            fig_bar_yr = style_plotly(fig_bar_yr, height=440)
            fig_bar_yr.update_layout(
                margin=dict(l=16, r=16, t=56, b=28),
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0,
                    title_text="", font=dict(size=11), bgcolor="rgba(0,0,0,0)",
                ),
            )
            st.plotly_chart(fig_bar_yr, use_container_width=True)

        with col_r:
            st.markdown("##### Heatmap Korelasi Pearson")
            short_corr_labels = {
                "temperature_2m_mean": "Suhu Avg",
                "temperature_2m_max": "Suhu Max",
                "temperature_2m_min": "Suhu Min",
                "wind_speed_10m_max": "Angin Max",
                "wind_direction_10m_dominant": "Arah Angin",
                "sunshine_duration": "Sinar Matahari",
                "precipitation_sum": "Hujan",
                "relative_humidity_2m_mean": "Kelembapan",
                "wind_speed_10m_mean": "Angin Avg",
                "pm25_hari_ini": "PM2.5 Hari H",
                "pm25_besok": "PM2.5 H+1",
            }
            corr_raw = df[FEATURES + ["pm25_besok"]].corr(method="pearson")
            corr_df = corr_raw.rename(index=short_corr_labels, columns=short_corr_labels).round(2)
            fig_corr = px.imshow(
                corr_df, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"
            )
            fig_corr.update_traces(textfont=dict(size=9))
            fig_corr.update_layout(
                height=440, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=16, r=16, t=16, b=24),
                coloraxis_colorbar=dict(thickness=14, len=0.85, title="r"),
            )
            fig_corr.update_xaxes(tickangle=-35, tickfont=dict(size=10))
            fig_corr.update_yaxes(tickfont=dict(size=10))
            st.plotly_chart(fig_corr, use_container_width=True)

        if os.path.exists(EXCEL_PATH):
            with open(EXCEL_PATH, "rb") as f_xl:
                st.download_button(
                    label="⬇️ Unduh Dataset Penelitian Ternormalisasi (.xlsx)",
                    data=f_xl.read(),
                    file_name="Dataset_Kubu_Raya_PM25_H1_Normalized.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

# ------------------------------------------------------------------------------
# TAB 3: EVALUASI SPLIT ACAK 80:20
# ------------------------------------------------------------------------------
with tab3:
    render_html(f'<div class="section-title">Evaluasi Pembagian Acak Terstratifikasi 80:20 ({ds_info["n_test_split"]} Sampel Uji)</div>')
    df_t41 = pd.DataFrame(meta["split_80_20_metrics"])

    m_cols = st.columns(3)
    accent_list = ["#64748B", "#2563EB", "#10B981"]
    for idx_r, row_m in enumerate(meta["split_80_20_metrics"]):
        roc_val = row_m.get("ROC-AUC (Micro-OvR)")
        roc_txt = f"ROC-AUC Micro: {roc_val:.4f}" if roc_val is not None else "Baseline tanpa probabilitas"
        with m_cols[idx_r]:
            render_kpi_card(
                str(row_m["Model"]),
                f"{float(row_m['Accuracy'])*100:.2f}%",
                f"Macro-F1: {float(row_m['Macro-F1']):.4f} · {roc_txt}",
                accent_list[idx_r],
            )

    st.write("")
    st.dataframe(
        df_t41,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", format="%.4f", min_value=0.0, max_value=1.0),
            "Precision (Weighted)": st.column_config.NumberColumn("Precision (W)", format="%.4f"),
            "Recall (Weighted)": st.column_config.NumberColumn("Recall (W)", format="%.4f"),
            "F1-Score (Weighted)": st.column_config.NumberColumn("F1-Score (W)", format="%.4f"),
            "Macro-F1": st.column_config.ProgressColumn("Macro-F1", format="%.4f", min_value=0.0, max_value=1.0),
            "ROC-AUC (W-OvR)": st.column_config.NumberColumn("ROC-AUC (W-OvR)", format="%.4f"),
            "ROC-AUC (Micro-OvR)": st.column_config.NumberColumn("ROC-AUC (Micro)", format="%.4f"),
        },
    )

    metric_cols = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1-Score (Weighted)", "Macro-F1"]
    melt_m = df_t41.melt(id_vars="Model", value_vars=metric_cols, var_name="Metrik", value_name="Nilai")
    fig_m = px.bar(
        melt_m, x="Metrik", y="Nilai", color="Model", barmode="group", text_auto=".3f",
        color_discrete_map=MODEL_COLORS,
        title="Perbandingan Lima Metrik Utama (Split Acak 80:20)",
    )
    fig_m.update_traces(textposition="outside")
    fig_m.update_yaxes(range=[0.50, 0.88])
    st.plotly_chart(style_plotly(fig_m, height=370), use_container_width=True)

    render_html('<div class="section-title">Confusion Matrix Berdampingan (XGBoost vs MLP)</div>')
    cm_col1, cm_col2 = st.columns(2)
    short_lbl = ["Baik", "Sedang", "Tidak Sehat", "Sgt Tdk Sehat"]

    with cm_col1:
        cm_x = np.array(meta["cm_xgb"])
        fig_cmx = px.imshow(
            cm_x, text_auto=True, color_continuous_scale="Blues",
            x=short_lbl, y=short_lbl,
            labels=dict(x="Prediksi (H+1)", y="Aktual (H+1)", color="Jumlah"),
            title=f"XGBoost ({int(np.trace(cm_x))}/{int(cm_x.sum())} Benar)",
        )
        fig_cmx.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=12, r=12, t=48, b=16))
        st.plotly_chart(fig_cmx, use_container_width=True)

    with cm_col2:
        cm_m = np.array(meta["cm_mlp"])
        fig_cmm = px.imshow(
            cm_m, text_auto=True, color_continuous_scale="Greens",
            x=short_lbl, y=short_lbl,
            labels=dict(x="Prediksi (H+1)", y="Aktual (H+1)", color="Jumlah"),
            title=f"MLP ({int(np.trace(cm_m))}/{int(cm_m.sum())} Benar)",
        )
        fig_cmm.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=12, r=12, t=48, b=16))
        st.plotly_chart(fig_cmm, use_container_width=True)

    c_tbl, c_roc = st.columns([1.25, 1])
    with c_tbl:
        render_html('<div class="section-title">Laporan Klasifikasi per Kelas</div>')
        df_t42 = pd.DataFrame(meta["split_80_20_per_class"])
        col_cfg_42 = {
            c: st.column_config.NumberColumn(c, format="%.2f")
            for c in df_t42.columns if c not in ["Kelas Target (H+1)", "Support"]
        }
        st.dataframe(df_t42, use_container_width=True, hide_index=True, column_config=col_cfg_42)

    with c_roc:
        render_html('<div class="section-title">Kurva ROC Multi-Class (Micro-OvR)</div>')
        roc_x = meta["roc_curves"]["xgb"]
        roc_m = meta["roc_curves"]["mlp"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=roc_x["fpr"], y=roc_x["tpr"], mode="lines",
            name=f"XGBoost (AUC = {roc_x['auc_micro']:.4f})", line=dict(color="#2563EB", width=2.8),
        ))
        fig_roc.add_trace(go.Scatter(
            x=roc_m["fpr"], y=roc_m["tpr"], mode="lines",
            name=f"MLP (AUC = {roc_m['auc_micro']:.4f})", line=dict(color="#10B981", width=2.8),
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Acak (0.50)",
            line=dict(color="#94A3B8", dash="dash", width=1.4),
        ))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(style_plotly(fig_roc, height=340), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: KRONOLOGIS 2026, CV 5-FOLD x 3 & BOBOT KELAS
# ------------------------------------------------------------------------------
with tab4:
    render_html('<div class="section-title">Stabilitas Repeated Stratified 5-Fold CV × 3 (15 Evaluasi)</div>')
    stab = meta["cv_stability_check"]

    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi_card("CV 5×3 — MLP", f"{stab['mlp_acc_mean']*100:.2f}%", f"Simpangan baku: ± {stab['mlp_acc_std']*100:.2f}%", "#10B981")
    with s2:
        render_kpi_card("CV 5×3 — XGBoost", f"{stab['xgb_acc_mean']*100:.2f}%", f"Simpangan baku: ± {stab['xgb_acc_std']*100:.2f}%", "#2563EB")
    with s3:
        render_kpi_card(
            "Selisih (XGB − MLP)",
            f"{stab['diff_xgb_minus_mlp_pts']:+.2f} poin",
            f"Std terbesar CV: ± {stab['max_std_pts']:.2f} poin",
            "#F59E0B",
        )

    if abs(stab["diff_xgb_minus_mlp_pts"]) < stab["max_std_pts"]:
        render_callout(
            "💡 Kesimpulan Uji Stabilitas Lintas Fold",
            f"Selisih rata-rata akurasi XGBoost dan MLP (<b>{stab['diff_xgb_minus_mlp_pts']:+.2f} poin</b>) "
            f"lebih kecil daripada simpangan baku terbesar CV (<b>±{stab['max_std_pts']:.2f} poin</b>), "
            "sehingga kinerja keduanya secara praktis dinilai <b>kompetitif / seimbang</b>.",
            accent="#2563EB",
        )

    df_3s = pd.DataFrame(meta["three_schemes_summary"])
    fig_3s = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Perbandingan Akurasi Lintas 3 Skema", "Perbandingan Macro-F1 Lintas 3 Skema"),
    )
    err_map = {
        "Persistence": [0, 0, stab["base_acc_std"]],
        "XGBoost": [0, 0, stab["xgb_acc_std"]],
        "MLP": [0, 0, stab["mlp_acc_std"]],
    }
    for m_key in ["Persistence", "XGBoost", "MLP"]:
        fig_3s.add_trace(
            go.Bar(
                name=m_key, x=df_3s["Skema Evaluasi"], y=df_3s[f"{m_key} Acc"],
                error_y=dict(type="data", array=err_map[m_key], visible=True),
                marker_color=MODEL_COLORS[m_key],
            ),
            row=1, col=1,
        )
        fig_3s.add_trace(
            go.Bar(
                name=m_key, x=df_3s["Skema Evaluasi"], y=df_3s[f"{m_key} MF1"],
                marker_color=MODEL_COLORS[m_key], showlegend=False,
            ),
            row=1, col=2,
        )
    fig_3s.update_layout(barmode="group")
    fig_3s.update_yaxes(range=[0.35, 0.86])
    st.plotly_chart(style_plotly(fig_3s, height=390), use_container_width=True)

    col_ch, col_cv = st.columns([1, 1.35])
    with col_ch:
        render_html('<div class="section-title">Uji Kronologis (Latih 2022–2025 vs Uji 2026)</div>')
        df_ch = pd.DataFrame(meta["chrono_2026_metrics"])[["Model", "Accuracy", "F1-Score (Weighted)", "Macro-F1"]]
        st.dataframe(
            df_ch,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.ProgressColumn("Accuracy", format="%.4f", min_value=0.0, max_value=1.0),
                "F1-Score (Weighted)": st.column_config.NumberColumn("F1 (Weighted)", format="%.4f"),
                "Macro-F1": st.column_config.NumberColumn("Macro-F1", format="%.4f"),
            },
        )
        render_callout(
            "⚠️ Pergeseran Distribusi (Distribution Shift) 2026",
            f"Data latih 2022–2025 hanya memiliki <b>{ds_info['n_ext_train_chrono']} hari</b> kategori Sangat Tidak Sehat/Berbahaya, "
            f"sedangkan pada uji 1 tahun terakhir (2026) melonjak tajam menjadi <b>{ds_info['n_ext_test_chrono']} hari</b>.",
            accent="#F97316",
        )

    with col_cv:
        render_html('<div class="section-title">Sensitivitas Pembobotan Kelas (CV 5-Fold × 3)</div>')
        df_cv = pd.DataFrame(meta["cv_5x3_sensitivity"])
        st.dataframe(
            df_cv,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.NumberColumn("Acc", format="%.4f"),
                "Std Accuracy": st.column_config.NumberColumn("Std", format="%.4f"),
                "F1-Score (Weighted)": st.column_config.NumberColumn("F1 (W)", format="%.4f"),
                "Macro-F1": st.column_config.NumberColumn("Macro-F1", format="%.4f"),
                "Recall Tidak Sehat": st.column_config.ProgressColumn("Rec. Tdk Sehat", format="%.4f", min_value=0.0, max_value=1.0),
                "Recall Sangat Tidak Sehat / Berbahaya": st.column_config.ProgressColumn("Rec. Ekstrem", format="%.4f", min_value=0.0, max_value=1.0),
            },
        )

# ------------------------------------------------------------------------------
# TAB 5: FEATURE IMPORTANCE CUACA
# ------------------------------------------------------------------------------
with tab5:
    render_html('<div class="section-title">Kontribusi Fitur Prediktor & 9 Parameter Cuaca (XGBoost)</div>')

    fi_all_df = pd.DataFrame(
        [{"Fitur": FEATURE_LABELS.get(k, k), "Kode": k, "Skor Importance": v} for k, v in meta["feature_importance_all"].items()]
    ).sort_values(by="Skor Importance", ascending=True)

    fi_w_df = pd.DataFrame(
        [{"Parameter Cuaca": FEATURE_LABELS.get(k, k), "Kode": k, "Kontribusi Relatif (%)": v} for k, v in meta["weather_importance_pct"].items()]
    ).sort_values(by="Kontribusi Relatif (%)", ascending=True)

    top_weather = list(meta["weather_importance_pct"].items())[:2]
    if len(top_weather) >= 2:
        render_callout(
            "🌦️ Faktor Meteorologi Paling Berpengaruh",
            f"Di luar indeks <b>pm25_hari_ini</b>, dua parameter cuaca paling dominan terhadap keparahan PM2.5 besok (H+1) adalah "
            f"<b>{FEATURE_LABELS.get(top_weather[0][0], top_weather[0][0])} ({top_weather[0][1]:.2f}%)</b> dan "
            f"<b>{FEATURE_LABELS.get(top_weather[1][0], top_weather[1][0])} ({top_weather[1][1]:.2f}%)</b>.",
            accent="#10B981",
        )

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        fig_fi1 = px.bar(
            fi_all_df, x="Skor Importance", y="Fitur", orientation="h", text_auto=".4f",
            color_discrete_sequence=["#2563EB"],
            title="Feature Importance 10 Fitur Keseluruhan",
        )
        fig_fi1.update_traces(textposition="outside")
        fig_fi1.update_xaxes(range=[0, float(np.max(fi_all_df["Skor Importance"].to_numpy())) * 1.22])
        st.plotly_chart(style_plotly(fig_fi1, height=430), use_container_width=True)

    with f_col2:
        fig_fi2 = px.bar(
            fi_w_df, x="Kontribusi Relatif (%)", y="Parameter Cuaca", orientation="h", text_auto=".2f",
            color_discrete_sequence=["#10B981"],
            title="Kontribusi Relatif 9 Parameter Meteorologi (%)",
        )
        fig_fi2.update_traces(textposition="outside")
        fig_fi2.update_xaxes(range=[0, float(np.max(fi_w_df["Kontribusi Relatif (%)"].to_numpy())) * 1.22])
        st.plotly_chart(style_plotly(fig_fi2, height=430), use_container_width=True)
