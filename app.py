from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="EDA & Evaluasi Metric - Beijing PM2.5",
    layout="wide",
)

# Relative path agar aplikasi berjalan stabil di lokal (Windows) maupun Streamlit Cloud (Linux)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATHS = [
    BASE_DIR / "data" / "PRSA_data_2010.1.1-2014.12.31.csv",
    BASE_DIR / "PRSA_data_2010.1.1-2014.12.31.csv",
]
TARGET_COL = "pm2.5"
NUMERIC_FEATURES = ["month", "day", "hour", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
CATEGORICAL_FEATURES = ["cbwd"]


@st.cache_data(show_spinner=False)
def load_dataset(uploaded_file=None) -> tuple[pd.DataFrame, str]:
    """Memuat dataset dari upload pengguna atau file CSV lokal berbasis relative path."""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        source_label = f"File upload: {uploaded_file.name}"
    else:
        csv_path = next((p for p in DEFAULT_DATA_PATHS if p.exists()), None)
        if csv_path is None:
            raise FileNotFoundError(
                "Dataset tidak ditemukan di folder 'data/' maupun root direktori. "
                "Pastikan 'PRSA_data_2010.1.1-2014.12.31.csv' tersedia di repository."
            )
        df = pd.read_csv(csv_path)
        source_label = f"File lokal: {csv_path.relative_to(BASE_DIR)}"

    # Bentuk kolom waktu apabila komponen tanggal lengkap tersedia
    date_cols = {"year", "month", "day", "hour"}
    if date_cols.issubset(df.columns):
        df["datetime"] = pd.to_datetime(
            df[["year", "month", "day", "hour"]], errors="coerce"
        )
    return df, source_label


@st.cache_data(show_spinner=False)
def train_and_evaluate(
    df: pd.DataFrame,
    model_name: str,
    split_mode: str,
    test_size: float,
) -> dict:
    """Melatih model regresi baseline untuk memprediksi pm2.5 dan menghitung MAE, RMSE, R2."""
    work_df = df.dropna(subset=[TARGET_COL]).copy()
    feature_cols = [
        c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in work_df.columns
    ]
    num_cols = [c for c in NUMERIC_FEATURES if c in work_df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in work_df.columns]

    X = work_df[feature_cols]
    y = work_df[TARGET_COL].astype(float)

    if split_mode == "Kronologis (2010-2013 Train, 2014 Test)" and "year" in work_df.columns:
        train_mask = work_df["year"] < 2014
        if train_mask.sum() > 0 and (~train_mask).sum() > 0:
            X_train, X_test = X[train_mask], X[~train_mask]
            y_train, y_test = y[train_mask], y[~train_mask]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )

    if model_name == "HistGradientBoostingRegressor":
        estimator = HistGradientBoostingRegressor(max_iter=150, random_state=42)
    else:
        estimator = LinearRegression()

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "mae": float(mae),
        "rmse": rmse,
        "r2": float(r2),
        "y_test": y_test.reset_index(drop=True),
        "y_pred": pd.Series(y_pred, name="predicted"),
        "features": feature_cols,
    }


# Sidebar: sumber data dan filter interaktif
st.sidebar.header("Konfigurasi Data")
uploaded_csv = st.sidebar.file_uploader(
    "Unggah CSV lain (opsional)", type=["csv"]
)

try:
    raw_df, data_source = load_dataset(uploaded_csv)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

df_filtered = raw_df.copy()

if "year" in df_filtered.columns:
    years = sorted(df_filtered["year"].dropna().astype(int).unique().tolist())
    selected_years = st.sidebar.multiselect(
        "Filter Tahun", options=years, default=years
    )
    if selected_years:
        df_filtered = df_filtered[df_filtered["year"].isin(selected_years)]

if "cbwd" in df_filtered.columns:
    wind_dirs = sorted(df_filtered["cbwd"].dropna().astype(str).unique().tolist())
    selected_dirs = st.sidebar.multiselect(
        "Filter Arah Angin (cbwd)", options=wind_dirs, default=wind_dirs
    )
    if selected_dirs:
        df_filtered = df_filtered[df_filtered["cbwd"].astype(str).isin(selected_dirs)]

drop_na_target = st.sidebar.checkbox(
    "Hapus baris dengan missing values pm2.5 pada visualisasi", value=False
)
if drop_na_target and TARGET_COL in df_filtered.columns:
    df_filtered = df_filtered.dropna(subset=[TARGET_COL])

# Header utama
st.title("Eksplorasi Data (EDA) & Evaluasi Metric - Beijing PM2.5")
st.caption(f"Sumber aktif: {data_source}")

if df_filtered.empty:
    st.warning("Data kosong setelah filter diterapkan. Ubah filter pada sidebar.")
    st.stop()

# KPI / Ringkasan utama
n_rows, n_cols = df_filtered.shape
n_missing_total = int(df_filtered.isna().sum().sum())
n_duplicates = int(df_filtered.duplicated().sum())

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Jumlah Baris", f"{n_rows:,}")
col2.metric("Jumlah Kolom", f"{n_cols}")
col3.metric("Total Missing Values", f"{n_missing_total:,}")
col4.metric("Baris Duplikat", f"{n_duplicates:,}")
if TARGET_COL in df_filtered.columns and df_filtered[TARGET_COL].notna().any():
    col5.metric("Rata-rata pm2.5", f"{df_filtered[TARGET_COL].mean():.2f}")
else:
    col5.metric("Rata-rata pm2.5", "N/A")

# Navigasi berbasis tab untuk memisahkan alur EDA dan evaluasi metric
tab_preview, tab_quality, tab_stats, tab_viz, tab_corr, tab_model = st.tabs(
    [
        "Pratinjau Data",
        "Kualitas & Tipe Kolom",
        "Statistik Deskriptif",
        "Distribusi & Tren",
        "Korelasi Fitur",
        "Evaluasi Metric Model",
    ]
)

with tab_preview:
    st.subheader("Pratinjau Dataset")
    n_preview = st.slider("Jumlah baris ditampilkan", min_value=5, max_value=100, value=20)
    st.dataframe(df_filtered.head(n_preview), use_container_width=True)

with tab_quality:
    st.subheader("Dimensi, Tipe Kolom, Missing Values, dan Duplikat")
    schema_df = pd.DataFrame(
        {
            "Kolom": df_filtered.columns,
            "Tipe Data": df_filtered.dtypes.astype(str).values,
            "Non-Null": df_filtered.notna().sum().values,
            "Missing": df_filtered.isna().sum().values,
            "Missing (%)": (df_filtered.isna().mean() * 100).round(2).values,
            "Nilai Unik": df_filtered.nunique(dropna=True).values,
        }
    )
    st.dataframe(schema_df, use_container_width=True, hide_index=True)

    missing_series = df_filtered.isna().sum()
    missing_series = missing_series[missing_series > 0]
    if not missing_series.empty:
        fig_miss, ax_miss = plt.subplots(figsize=(8, 3))
        sns.barplot(x=missing_series.index, y=missing_series.values, ax=ax_miss, color="#4C78A8")
        ax_miss.set_title("Jumlah Missing Values per Kolom")
        ax_miss.set_ylabel("Jumlah Baris Kosong")
        ax_miss.set_xlabel("Kolom")
        st.pyplot(fig_miss)
        plt.close(fig_miss)
    else:
        st.info("Tidak terdapat missing values pada subset data yang dipilih.")

with tab_stats:
    st.subheader("Statistik Deskriptif Kolom Numerik")
    numeric_cols_all = [
        c for c in df_filtered.select_dtypes(include=[np.number]).columns if c != "No"
    ]
    if numeric_cols_all:
        desc_df = df_filtered[numeric_cols_all].describe().T.round(2)
        st.dataframe(desc_df, use_container_width=True)
    else:
        st.info("Tidak ditemukan kolom numerik.")

    cat_cols_all = df_filtered.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols_all:
        st.subheader("Distribusi Kolom Kategorikal")
        for col in cat_cols_all:
            vc = df_filtered[col].value_counts(dropna=False).reset_index()
            vc.columns = [col, "Jumlah"]
            vc["Persentase (%)"] = (vc["Jumlah"] / len(df_filtered) * 100).round(2)
            st.dataframe(vc, use_container_width=True, hide_index=True)

with tab_viz:
    st.subheader("Visualisasi Distribusi dan Deteksi Outlier")
    plot_numeric_cols = [
        c for c in df_filtered.select_dtypes(include=[np.number]).columns if c != "No"
    ]
    if plot_numeric_cols:
        default_idx = plot_numeric_cols.index(TARGET_COL) if TARGET_COL in plot_numeric_cols else 0
        selected_col = st.selectbox(
            "Pilih fitur numerik", options=plot_numeric_cols, index=default_idx
        )
        col_left, col_right = st.columns(2)
        valid_series = df_filtered[selected_col].dropna()

        with col_left:
            fig_hist, ax_hist = plt.subplots(figsize=(6, 3.8))
            sns.histplot(valid_series, bins=40, kde=True, ax=ax_hist, color="#2A9D8F")
            ax_hist.set_title(f"Distribusi {selected_col}")
            ax_hist.set_xlabel(selected_col)
            ax_hist.set_ylabel("Frekuensi")
            st.pyplot(fig_hist)
            plt.close(fig_hist)

        with col_right:
            fig_box, ax_box = plt.subplots(figsize=(6, 3.8))
            sns.boxplot(x=valid_series, ax=ax_box, color="#E9C46A")
            ax_box.set_title(f"Boxplot {selected_col}")
            ax_box.set_xlabel(selected_col)
            st.pyplot(fig_box)
            plt.close(fig_box)

    if "datetime" in df_filtered.columns and TARGET_COL in df_filtered.columns:
        st.subheader("Tren Rata-rata Bulanan pm2.5")
        monthly = (
            df_filtered.dropna(subset=["datetime", TARGET_COL])
            .set_index("datetime")[TARGET_COL]
            .resample("ME")
            .mean()
        )
        if not monthly.empty:
            fig_ts, ax_ts = plt.subplots(figsize=(10, 3.5))
            ax_ts.plot(monthly.index, monthly.values, marker="o", linewidth=1.6, color="#E76F51")
            ax_ts.set_title("Rata-rata Bulanan Konsentrasi pm2.5")
            ax_ts.set_xlabel("Periode")
            ax_ts.set_ylabel("pm2.5 (µg/m³)")
            ax_ts.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig_ts)
            plt.close(fig_ts)

with tab_corr:
    st.subheader("Matriks Korelasi Pearson")
    corr_cols = [
        c for c in df_filtered.select_dtypes(include=[np.number]).columns if c != "No"
    ]
    if len(corr_cols) >= 2:
        corr_matrix = df_filtered[corr_cols].corr(numeric_only=True)
        fig_corr, ax_corr = plt.subplots(figsize=(9, 6))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
            ax=ax_corr,
        )
        ax_corr.set_title("Heatmap Korelasi Fitur Numerik")
        st.pyplot(fig_corr)
        plt.close(fig_corr)
    else:
        st.info("Diperlukan minimal dua kolom numerik untuk menghitung korelasi.")

with tab_model:
    st.subheader("Evaluasi Metric Model Regresi Baseline (Target: pm2.5)")
    can_train = TARGET_COL in raw_df.columns and all(
        c in raw_df.columns for c in ["DEWP", "TEMP", "PRES", "Iws"]
    )
    if not can_train:
        st.info(
            "Dataset aktif tidak memiliki kolom target 'pm2.5' atau fitur meteorologi utama "
            "untuk menjalankan evaluasi model regresi baseline."
        )
    else:
        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            model_choice = st.selectbox(
                "Pilih Model",
                options=["LinearRegression", "HistGradientBoostingRegressor"],
            )
        with ctrl2:
            split_choice = st.selectbox(
                "Skema Pembagian Data",
                options=[
                    "Kronologis (2010-2013 Train, 2014 Test)",
                    "Random Split",
                ],
            )
        with ctrl3:
            test_ratio = st.slider(
                "Proporsi Test (untuk Random Split)",
                min_value=0.1,
                max_value=0.4,
                value=0.2,
                step=0.05,
            )

        # Model dilatih pada raw_df agar pembandingan kronologis konsisten
        eval_res = train_and_evaluate(raw_df, model_choice, split_choice, test_ratio)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Data Train", f"{eval_res['n_train']:,}")
        m2.metric("Data Test", f"{eval_res['n_test']:,}")
        m3.metric("MAE", f"{eval_res['mae']:.2f}")
        m4.metric("RMSE", f"{eval_res['rmse']:.2f}")
        m5.metric("R²", f"{eval_res['r2']:.4f}")

        st.caption(f"Fitur digunakan: {', '.join(eval_res['features'])}")

        # Sampling titik untuk menjaga rendering scatter plot tetap ringan di cloud
        plot_df = pd.DataFrame(
            {"Actual": eval_res["y_test"], "Predicted": eval_res["y_pred"]}
        )
        sample_df = plot_df.sample(n=min(2000, len(plot_df)), random_state=42)

        fig_pred, ax_pred = plt.subplots(figsize=(7, 4.5))
        ax_pred.scatter(sample_df["Actual"], sample_df["Predicted"], alpha=0.35, s=14, color="#264653")
        max_val = float(max(sample_df["Actual"].max(), sample_df["Predicted"].max()))
        ax_pred.plot([0, max_val], [0, max_val], "r--", linewidth=1.3, label="Prediksi Ideal")
        ax_pred.set_title(f"Actual vs Predicted pm2.5 ({model_choice})")
        ax_pred.set_xlabel("Nilai Aktual pm2.5")
        ax_pred.set_ylabel("Nilai Prediksi pm2.5")
        ax_pred.legend()
        st.pyplot(fig_pred)
        plt.close(fig_pred)