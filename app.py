from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Air Quality (Beijing PM2.5)",
    page_icon=":material/air:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Relative path agar stabil di lokal (macOS/Windows) maupun Streamlit Community Cloud (Linux)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATHS = [
    BASE_DIR / "data" / "PRSA_data_2010.1.1-2014.12.31.csv",
    BASE_DIR / "PRSA_data_2010.1.1-2014.12.31.csv",
]

TARGET_COL = "pm2.5"
MODEL_NUMERIC_FEATURES = [
    "day",
    "DEWP",
    "TEMP",
    "PRES",
    "Iws",
    "Is",
    "Ir",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]
CATEGORICAL_FEATURES = ["cbwd"]

DATA_DICTIONARY = pd.DataFrame(
    [
        ("No", "int64", "Nomor urut observasi"),
        ("year", "int64", "Tahun pencatatan (2010–2014)"),
        ("month", "int64", "Bulan pencatatan (1–12)"),
        ("day", "int64", "Tanggal pencatatan (1–31)"),
        ("hour", "int64", "Jam pencatatan (0–23)"),
        ("pm2.5", "float64", "Target: konsentrasi PM2.5 (µg/m³)"),
        ("DEWP", "int64", "Titik embun / Dew Point (°C)"),
        ("TEMP", "float64", "Suhu udara (°C)"),
        ("PRES", "float64", "Tekanan atmosfer (hPa)"),
        ("cbwd", "object", "Arah angin gabungan (NW, NE, SE, cv)"),
        ("Iws", "float64", "Kecepatan angin kumulatif (m/s)"),
        ("Is", "int64", "Akumulasi jam turun salju"),
        ("Ir", "int64", "Akumulasi jam turun hujan"),
    ],
    columns=["Kolom", "Tipe Data", "Deskripsi"],
)


def categorize_pm25(value: float) -> str:
    """Klasifikasi sederhana tingkat konsentrasi PM2.5 (µg/m³)."""
    if value <= 12.0:
        return "Baik"
    if value <= 35.4:
        return "Sedang"
    if value <= 55.4:
        return "Tidak Sehat (Kelompok Sensitif)"
    if value <= 150.4:
        return "Tidak Sehat"
    if value <= 250.4:
        return "Sangat Tidak Sehat"
    return "Berbahaya"


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan representasi siklikal sin/cos untuk fitur waktu (hour & month)."""
    out = df.copy()
    if "hour" in out.columns:
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    if "month" in out.columns:
        out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
        out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    return out


def build_preprocessor(use_pca: bool = False, n_components: int = 8):
    """Pipeline preprocessing standar: imputasi, scaling, one-hot encoding, dan opsi PCA."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, MODEL_NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )
    if use_pca:
        return Pipeline(
            steps=[
                ("ct", col_transformer),
                ("pca", PCA(n_components=n_components, random_state=42)),
            ]
        )
    return col_transformer


@st.cache_data(show_spinner=False)
def load_dataset() -> tuple[pd.DataFrame, str]:
    """Memuat dataset Beijing PM2.5 dari relative path repository."""
    csv_path = next((p for p in DEFAULT_DATA_PATHS if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            "Dataset tidak ditemukan di folder 'data/' maupun root direktori. "
            "Pastikan 'PRSA_data_2010.1.1-2014.12.31.csv' tersedia di repository."
        )
    df = pd.read_csv(csv_path)
    date_cols = {"year", "month", "day", "hour"}
    if date_cols.issubset(df.columns):
        df["datetime"] = pd.to_datetime(
            df[["year", "month", "day", "hour"]], errors="coerce"
        )
    return df, str(csv_path.relative_to(BASE_DIR))


def split_dataset(df: pd.DataFrame, split_mode: str, test_size: float = 0.2):
    """Membagi data secara kronologis (anti data leakage) atau random split."""
    clean = df.dropna(subset=[TARGET_COL]).copy()
    if "datetime" in clean.columns:
        clean = clean.sort_values("datetime").reset_index(drop=True)
    clean_fe = add_cyclical_features(clean)

    X = clean_fe[MODEL_NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = clean_fe[TARGET_COL].astype(float)

    if split_mode == "Kronologis (2010–2013 Train, 2014 Test)" and "year" in clean_fe.columns:
        train_mask = clean_fe["year"] < 2014
        if train_mask.sum() > 0 and (~train_mask).sum() > 0:
            return X[train_mask], X[~train_mask], y[train_mask], y[~train_mask], clean_fe
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    return X_train, X_test, y_train, y_test, clean_fe


@st.cache_data(show_spinner=False)
def run_pca_analysis(df: pd.DataFrame) -> dict:
    """Menghitung PCA pada fitur numerik terstandarisasi untuk analisis reduksi dimensi."""
    clean = df.dropna(subset=[TARGET_COL]).copy()
    clean_fe = add_cyclical_features(clean)
    X_num = clean_fe[MODEL_NUMERIC_FEATURES]
    y_vals = clean_fe[TARGET_COL].astype(float).values

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = num_pipe.fit_transform(X_num)
    pca = PCA(random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    loadings = pd.DataFrame(
        pca.components_[:3].T,
        index=MODEL_NUMERIC_FEATURES,
        columns=["PC1", "PC2", "PC3"],
    ).round(4)

    return {
        "explained_ratio": pca.explained_variance_ratio_,
        "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_),
        "X_pca_2d": X_pca[:, :2],
        "y": y_vals,
        "loadings": loadings,
    }


@st.cache_resource(show_spinner=False)
def fit_all_models(
    df: pd.DataFrame,
    split_mode: str,
    test_size: float,
    use_pca: bool,
    n_pca: int,
    run_tuning: bool = False,
) -> dict:
    """Melatih model regresi baseline, pembanding, dan model terbaik (HistGradientBoosting)."""
    X_train, X_test, y_train, y_test, _ = split_dataset(df, split_mode, test_size)

    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.08, max_depth=6, random_state=42
        ),
    }

    results = {}
    fitted_pipelines = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(use_pca=use_pca, n_components=n_pca)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred)),
            "y_pred": pred,
        }
        fitted_pipelines[name] = pipe

    tuning_info = None
    if run_tuning:
        base_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(use_pca=use_pca, n_components=n_pca)),
                ("model", HistGradientBoostingRegressor(random_state=42)),
            ]
        )
        param_dist = {
            "model__max_iter": [120, 180, 240, 300],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_leaf": [15, 25, 40, 60],
            "model__l2_regularization": [0.0, 0.5, 1.0, 2.0],
        }
        cv = TimeSeriesSplit(n_splits=3)
        search = RandomizedSearchCV(
            base_pipe,
            param_distributions=param_dist,
            n_iter=8,
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        pred_tuned = best_pipe.predict(X_test)

        results["HistGradientBoosting (Tuned)"] = {
            "MAE": float(mean_absolute_error(y_test, pred_tuned)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred_tuned))),
            "R2": float(r2_score(y_test, pred_tuned)),
            "y_pred": pred_tuned,
        }
        fitted_pipelines["HistGradientBoosting (Tuned)"] = best_pipe

        cv_df = pd.DataFrame(search.cv_results_)[
            [
                "rank_test_score",
                "mean_test_score",
                "param_model__max_iter",
                "param_model__learning_rate",
                "param_model__max_depth",
                "param_model__min_samples_leaf",
                "param_model__l2_regularization",
            ]
        ].copy()
        cv_df["CV MAE"] = (-cv_df["mean_test_score"]).round(2)
        cv_df = cv_df.drop(columns=["mean_test_score"]).sort_values("rank_test_score")
        tuning_info = {
            "best_params": search.best_params_,
            "cv_table": cv_df.reset_index(drop=True),
        }

    metrics_df = pd.DataFrame(
        [
            {
                "Model": m,
                "MAE": round(v["MAE"], 2),
                "RMSE": round(v["RMSE"], 2),
                "R²": round(v["R2"], 4),
            }
            for m, v in results.items()
        ]
    ).sort_values("MAE")

    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "y_test": y_test.reset_index(drop=True),
        "results": results,
        "pipelines": fitted_pipelines,
        "metrics_df": metrics_df.reset_index(drop=True),
        "best_model_name": metrics_df.iloc[0]["Model"],
        "tuning_info": tuning_info,
    }


def validate_and_predict_batch(model_pipeline, input_df: pd.DataFrame) -> pd.DataFrame:
    """Memvalidasi kolom fitur wajib dan menghasilkan prediksi batch PM2.5."""
    required = ["month", "day", "hour", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir", "cbwd"]
    missing = [c for c in required if c not in input_df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file CSV: {', '.join(missing)}")

    fe_df = add_cyclical_features(input_df)
    preds = model_pipeline.predict(fe_df[MODEL_NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    preds = np.clip(preds, 0, None)

    out_df = input_df.copy()
    out_df["Prediksi_PM2.5"] = np.round(preds, 2)
    out_df["Kategori_Kualitas_Udara"] = [categorize_pm25(v) for v in out_df["Prediksi_PM2.5"]]
    return out_df


def get_model_config() -> tuple[str, float, bool, int]:
    """Mengambil konfigurasi modeling global dari session_state."""
    return (
        st.session_state.get("split_mode", "Kronologis (2010–2013 Train, 2014 Test)"),
        st.session_state.get("test_ratio", 0.2),
        st.session_state.get("use_pca_model", False),
        st.session_state.get("n_pca_components", 8),
    )


# ==================== MUAT DATA ====================
try:
    raw_df, data_source = load_dataset()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()


# ==================== DEFINISI HALAMAN ====================
def page_beranda():
    st.title("Analisis Kualitas Udara & Prediksi PM2.5 Beijing")
    st.write(
        "Aplikasi web interaktif berbasis **Streamlit** untuk eksplorasi data meteorologi, "
        "pengolahan fitur (*feature engineering*), reduksi dimensi, optimasi hyperparameter, "
        "evaluasi model regresi, serta penerapan prediksi konsentrasi **PM2.5** (µg/m³) "
        "secara satuan maupun massal."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observasi", f"{len(raw_df):,}")
    c2.metric("Jumlah Fitur", f"{raw_df.shape[1]}")
    c3.metric("Missing pm2.5", f"{int(raw_df[TARGET_COL].isna().sum()):,}")
    c4.metric("Rata-rata pm2.5", f"{raw_df[TARGET_COL].mean():.2f} µg/m³")

    st.subheader("Alur Kerja Sistem")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.info("**1. Tentang Dataset**\n\nStruktur, kamus kolom, dan sampel observasi 2010–2014.")
    s2.info("**2. EDA**\n\nKualitas data, statistik, distribusi, tren waktu, dan korelasi.")
    s3.info("**3. Pengolahan & Model**\n\nFeature engineering siklikal, PCA, tuning, dan evaluasi.")
    s4.info("**4. Penerapan**\n\nPrediksi satu kondisi dan batch upload CSV.")
    s5.info("**5. Kesimpulan**\n\nTemuan utama, keterbatasan, dan saran pengembangan.")

    st.subheader("Pendekatan Terbaik untuk Dataset Ini")
    st.markdown(
        "- **Validasi Kronologis (Anti Data Leakage):** Data 2010–2013 digunakan sebagai data latih dan tahun 2014 sebagai data uji karena observasi bersifat *hourly time series*.\n"
        "- **Feature Engineering Siklikal:** Transformasi `hour` dan `month` ke koordinat `sin`/`cos` agar sifat siklikal waktu tetap terjaga.\n"
        "- **Algoritma Utama `HistGradientBoostingRegressor`:** Menangkap hubungan non-linear antar variabel meteorologi dengan kecepatan latih tinggi dan penggunaan memori aman untuk Streamlit Community Cloud."
    )


def page_dataset():
    st.title("Tentang Dataset Beijing PM2.5")
    st.write(
        "Dataset `PRSA_data_2010.1.1-2014.12.31.csv` berisi rekaman per jam mengenai "
        "konsentrasi partikulat halus **PM2.5** dan kondisi meteorologi di Beijing pada periode "
        "**1 Januari 2010 hingga 31 Desember 2014**."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah Baris", f"{raw_df.shape[0]:,}")
    k2.metric("Jumlah Kolom", f"{raw_df.shape[1]}")
    k3.metric("Total Missing Values", f"{int(raw_df.isna().sum().sum()):,}")
    k4.metric("Baris Duplikat", f"{int(raw_df.duplicated().sum()):,}")

    st.subheader("Kamus Fitur")
    st.dataframe(DATA_DICTIONARY, use_container_width=True, hide_index=True)

    st.subheader("Pratinjau Dataset")
    n_rows = st.slider("Jumlah baris pratinjau", 5, 100, 20)
    st.dataframe(raw_df.head(n_rows), use_container_width=True)


def page_eda():
    st.title("Eksplorasi Data (EDA)")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        years = sorted(raw_df["year"].dropna().astype(int).unique().tolist())
        sel_years = st.multiselect("Filter Tahun", years, default=years)
    with col_f2:
        dirs = sorted(raw_df["cbwd"].dropna().astype(str).unique().tolist())
        sel_dirs = st.multiselect("Filter Arah Angin (cbwd)", dirs, default=dirs)
    with col_f3:
        drop_na_viz = st.checkbox("Hapus missing values pm2.5", value=False)

    df_eda = raw_df.copy()
    if sel_years:
        df_eda = df_eda[df_eda["year"].isin(sel_years)]
    if sel_dirs:
        df_eda = df_eda[df_eda["cbwd"].astype(str).isin(sel_dirs)]
    if drop_na_viz:
        df_eda = df_eda.dropna(subset=[TARGET_COL])

    if df_eda.empty:
        st.warning("Data kosong setelah filter diterapkan.")
        return

    t_qual, t_stat, t_dist, t_time, t_corr = st.tabs(
        [
            "Kualitas Data",
            "Statistik Deskriptif",
            "Distribusi & Outlier",
            "Tren & Pola Waktu",
            "Korelasi Fitur",
        ]
    )

    with t_qual:
        schema_df = pd.DataFrame(
            {
                "Kolom": df_eda.columns,
                "Tipe Data": df_eda.dtypes.astype(str).values,
                "Non-Null": df_eda.notna().sum().values,
                "Missing": df_eda.isna().sum().values,
                "Missing (%)": (df_eda.isna().mean() * 100).round(2).values,
                "Nilai Unik": df_eda.nunique(dropna=True).values,
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

        miss = df_eda.isna().sum()
        miss = miss[miss > 0]
        if not miss.empty:
            fig, ax = plt.subplots(figsize=(7, 3))
            sns.barplot(x=miss.index, y=miss.values, color="#4C78A8", ax=ax)
            ax.set_title("Jumlah Missing Values per Kolom")
            ax.set_ylabel("Jumlah Baris Kosong")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Tidak ada missing values pada subset data terpilih.")

    with t_stat:
        num_cols = [c for c in df_eda.select_dtypes(include=[np.number]).columns if c != "No"]
        st.subheader("Ringkasan Statistik Numerik")
        st.dataframe(df_eda[num_cols].describe().T.round(2), use_container_width=True)

        st.subheader("Distribusi Arah Angin (cbwd)")
        vc = df_eda["cbwd"].value_counts(dropna=False).reset_index()
        vc.columns = ["cbwd", "Jumlah"]
        vc["Persentase (%)"] = (vc["Jumlah"] / len(df_eda) * 100).round(2)
        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.dataframe(vc, use_container_width=True, hide_index=True)
        with c_right:
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.boxplot(
                data=df_eda.dropna(subset=[TARGET_COL]),
                x="cbwd",
                y=TARGET_COL,
                palette="Set2",
                ax=ax,
            )
            ax.set_title("Distribusi pm2.5 Berdasarkan Arah Angin")
            st.pyplot(fig)
            plt.close(fig)

    with t_dist:
        num_cols = [c for c in df_eda.select_dtypes(include=[np.number]).columns if c != "No"]
        sel_col = st.selectbox(
            "Pilih fitur numerik",
            options=num_cols,
            index=num_cols.index(TARGET_COL) if TARGET_COL in num_cols else 0,
        )
        valid = df_eda[sel_col].dropna()
        c_l, c_r = st.columns(2)
        with c_l:
            fig_h, ax_h = plt.subplots(figsize=(6, 3.6))
            sns.histplot(valid, bins=40, kde=True, color="#2A9D8F", ax=ax_h)
            ax_h.set_title(f"Histogram & KDE: {sel_col}")
            st.pyplot(fig_h)
            plt.close(fig_h)
        with c_r:
            fig_b, ax_b = plt.subplots(figsize=(6, 3.6))
            sns.boxplot(x=valid, color="#E9C46A", ax=ax_b)
            ax_b.set_title(f"Boxplot Outlier: {sel_col}")
            st.pyplot(fig_b)
            plt.close(fig_b)

    with t_time:
        valid_ts = df_eda.dropna(subset=["datetime", TARGET_COL])
        monthly = valid_ts.set_index("datetime")[TARGET_COL].resample("ME").mean()
        if not monthly.empty:
            fig_m, ax_m = plt.subplots(figsize=(10, 3.4))
            ax_m.plot(monthly.index, monthly.values, marker="o", linewidth=1.6, color="#E76F51")
            ax_m.set_title("Tren Rata-rata Bulanan pm2.5")
            ax_m.set_ylabel("pm2.5 (µg/m³)")
            ax_m.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig_m)
            plt.close(fig_m)

        c_t1, c_t2 = st.columns(2)
        with c_t1:
            by_month = valid_ts.groupby("month")[TARGET_COL].mean()
            fig_bm, ax_bm = plt.subplots(figsize=(5.5, 3.2))
            sns.barplot(x=by_month.index, y=by_month.values, color="#457B9D", ax=ax_bm)
            ax_bm.set_title("Rata-rata pm2.5 per Bulan")
            ax_bm.set_xlabel("Bulan")
            st.pyplot(fig_bm)
            plt.close(fig_bm)
        with c_t2:
            by_hour = valid_ts.groupby("hour")[TARGET_COL].mean()
            fig_bh, ax_bh = plt.subplots(figsize=(5.5, 3.2))
            ax_bh.plot(by_hour.index, by_hour.values, marker="o", color="#1D3557")
            ax_bh.set_title("Rata-rata pm2.5 per Jam")
            ax_bh.set_xlabel("Jam")
            ax_bh.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig_bh)
            plt.close(fig_bh)

    with t_corr:
        corr_cols = [c for c in df_eda.select_dtypes(include=[np.number]).columns if c != "No"]
        corr_mat = df_eda[corr_cols].corr(numeric_only=True)
        fig_c, ax_c = plt.subplots(figsize=(9, 6))
        sns.heatmap(
            corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax_c
        )
        ax_c.set_title("Heatmap Korelasi Pearson Fitur Numerik")
        st.pyplot(fig_c)
        plt.close(fig_c)


def page_preprocessing():
    st.title("Preprocessing & Feature Engineering")
    split_mode, test_ratio, _, _ = get_model_config()

    with st.expander("Konfigurasi Split Data", expanded=False):
        split_mode = st.selectbox(
            "Skema Pembagian Data",
            options=["Kronologis (2010–2013 Train, 2014 Test)", "Random Split"],
            index=0 if split_mode.startswith("Kronologis") else 1,
            key="split_mode",
        )
        test_ratio = st.slider(
            "Proporsi Test (Random Split)", 0.1, 0.4, float(test_ratio), 0.05, key="test_ratio"
        )

    X_train, X_test, _, _, clean_fe = split_dataset(raw_df, split_mode, test_ratio)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Baris Awal", f"{len(raw_df):,}")
    p2.metric("Setelah Drop NaN Target", f"{len(clean_fe):,}")
    p3.metric("Data Train", f"{len(X_train):,}")
    p4.metric("Data Test", f"{len(X_test):,}")

    st.markdown(
        "1. **Pembersihan Target:** Baris tanpa nilai `pm2.5` (2.067 baris / 4,72%) dihapus agar proses pelatihan tidak bias.\n"
        "2. **Encoding Siklikal Waktu:** Kolom `hour` dan `month` dikonversi menjadi `hour_sin`, `hour_cos`, `month_sin`, dan `month_cos`.\n"
        "3. **Imputasi & Scaling:** Fitur numerik diproses menggunakan `SimpleImputer(strategy='median')` dan `StandardScaler()` di dalam `Pipeline` (fit hanya pada data train).\n"
        "4. **One-Hot Encoding:** Kolom kategorikal `cbwd` (`NW`, `NE`, `SE`, `cv`) dienkode dengan `OneHotEncoder(handle_unknown='ignore')`.\n"
        f"5. **Skema Split Aktif:** `{split_mode}`."
    )

    st.subheader("Pratinjau Data Latih Setelah Feature Engineering")
    st.dataframe(X_train.head(15), use_container_width=True)


def page_pca():
    st.title("Reduksi Dimensi (PCA)")
    pca_res = run_pca_analysis(raw_df)
    exp = pca_res["explained_ratio"]
    cum = pca_res["cumulative_ratio"]
    comp_idx = np.arange(1, len(exp) + 1)

    c_p1, c_p2 = st.columns([1.4, 1])
    with c_p1:
        fig_scree, ax_scree = plt.subplots(figsize=(7, 3.8))
        ax_scree.bar(comp_idx, exp * 100, alpha=0.75, color="#457B9D", label="Per Komponen (%)")
        ax_scree.plot(comp_idx, cum * 100, marker="o", color="#E63946", label="Kumulatif (%)")
        ax_scree.axhline(90, color="gray", linestyle="--", linewidth=1, label="Ambang 90%")
        ax_scree.set_xticks(comp_idx)
        ax_scree.set_xlabel("Principal Component")
        ax_scree.set_ylabel("Explained Variance (%)")
        ax_scree.set_title("Scree Plot Explained Variance Ratio")
        ax_scree.legend()
        st.pyplot(fig_scree)
        plt.close(fig_scree)
    with c_p2:
        var_df = pd.DataFrame(
            {
                "Komponen": [f"PC{i}" for i in comp_idx],
                "Variance (%)": np.round(exp * 100, 2),
                "Kumulatif (%)": np.round(cum * 100, 2),
            }
        )
        st.dataframe(var_df, use_container_width=True, hide_index=True)

    st.subheader("Kontribusi Fitur (Loadings PC1–PC3)")
    st.dataframe(pca_res["loadings"], use_container_width=True)

    rng = np.random.default_rng(42)
    idx_sample = rng.choice(len(pca_res["y"]), size=min(2500, len(pca_res["y"])), replace=False)
    fig_2d, ax_2d = plt.subplots(figsize=(8, 4.2))
    sc = ax_2d.scatter(
        pca_res["X_pca_2d"][idx_sample, 0],
        pca_res["X_pca_2d"][idx_sample, 1],
        c=pca_res["y"][idx_sample],
        cmap="viridis",
        s=12,
        alpha=0.55,
    )
    plt.colorbar(sc, ax=ax_2d, label="pm2.5 (µg/m³)")
    ax_2d.set_xlabel("PC1")
    ax_2d.set_ylabel("PC2")
    ax_2d.set_title("Proyeksi PCA 2D Fitur Numerik (Sampel 2.500 Observasi)")
    st.pyplot(fig_2d)
    plt.close(fig_2d)

    n_for_90 = int(np.argmax(cum >= 0.90) + 1)
    st.info(
        f"Dibutuhkan **{n_for_90} komponen utama** untuk mempertahankan minimal 90% variansi "
        f"dari {len(MODEL_NUMERIC_FEATURES)} fitur numerik."
    )


def page_optimization():
    st.title("Teknik Optimasi (HistGradientBoosting)")
    split_mode, test_ratio, use_pca_model, n_pca_components = get_model_config()

    st.write(
        "Optimasi hyperparameter dilakukan menggunakan **RandomizedSearchCV** (8 kombinasi kandidat) "
        "dengan validasi silang **TimeSeriesSplit (3 fold)** pada model terbaik "
        "`HistGradientBoostingRegressor`. Metode ini cepat, hemat memori di Streamlit Cloud, "
        "dan tetap menghormati urutan waktu data."
    )

    with st.expander("Opsi PCA pada Optimasi & Modeling", expanded=False):
        use_pca_model = st.checkbox("Aktifkan PCA pada pipeline model", value=use_pca_model, key="use_pca_model")
        n_pca_components = st.slider(
            "Jumlah komponen PCA", 3, len(MODEL_NUMERIC_FEATURES), n_pca_components, key="n_pca_components"
        )

    if st.button("Jalankan Optimasi Hyperparameter", type="primary"):
        st.session_state["run_tuning"] = True

    if st.session_state.get("run_tuning", False):
        with st.spinner("Menjalankan RandomizedSearchCV..."):
            bundle = fit_all_models(
                raw_df, split_mode, test_ratio, use_pca_model, n_pca_components, run_tuning=True
            )
        st.success("Optimasi selesai dijalankan.")
        info = bundle["tuning_info"]
        st.subheader("Parameter Terbaik")
        st.json(info["best_params"])
        st.subheader("Ringkasan Hasil Cross-Validation")
        st.dataframe(info["cv_table"], use_container_width=True, hide_index=True)

        base_m = bundle["results"]["HistGradientBoosting"]
        tuned_m = bundle["results"]["HistGradientBoosting (Tuned)"]
        comp_df = pd.DataFrame(
            {
                "Kondisi": ["Default", "Tuned"],
                "MAE": [round(base_m["MAE"], 2), round(tuned_m["MAE"], 2)],
                "RMSE": [round(base_m["RMSE"], 2), round(tuned_m["RMSE"], 2)],
                "R²": [round(base_m["R2"], 4), round(tuned_m["R2"], 4)],
            }
        )
        st.subheader("Perbandingan Sebelum vs Sesudah Tuning (Data Test)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Tekan tombol **Jalankan Optimasi Hyperparameter** untuk mencari kombinasi "
            "hyperparameter terbaik `HistGradientBoostingRegressor`."
        )


def page_modeling():
    st.title("Modelling & Evaluasi")
    split_mode, test_ratio, use_pca_model, n_pca_components = get_model_config()
    active_tuning = st.session_state.get("run_tuning", False)

    with st.spinner("Melatih dan mengevaluasi model..."):
        bundle = fit_all_models(
            raw_df, split_mode, test_ratio, use_pca_model, n_pca_components, run_tuning=active_tuning
        )

    best_name = bundle["best_model_name"]
    best_res = bundle["results"][best_name]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model Terbaik", best_name)
    m2.metric("MAE Terbaik", f"{best_res['MAE']:.2f}")
    m3.metric("RMSE Terbaik", f"{best_res['RMSE']:.2f}")
    m4.metric("R² Terbaik", f"{best_res['R2']:.4f}")

    st.caption(
        f"Split: `{split_mode}` | Data Train: {bundle['n_train']:,} | "
        f"Data Test: {bundle['n_test']:,} | PCA: {'Aktif' if use_pca_model else 'Tidak aktif'}"
    )
    st.dataframe(bundle["metrics_df"], use_container_width=True, hide_index=True)

    fig_cmp, ax_cmp = plt.subplots(figsize=(8, 3.2))
    mdf = bundle["metrics_df"].melt(id_vars="Model", value_vars=["MAE", "RMSE"])
    sns.barplot(data=mdf, x="Model", y="value", hue="variable", palette="Set2", ax=ax_cmp)
    ax_cmp.set_ylabel("Error (µg/m³)")
    ax_cmp.set_title("Perbandingan MAE & RMSE Antar Model")
    plt.xticks(rotation=12)
    st.pyplot(fig_cmp)
    plt.close(fig_cmp)

    inspect_model = st.selectbox(
        "Pilih model untuk diagnostik plot",
        options=list(bundle["results"].keys()),
        index=list(bundle["results"].keys()).index(best_name),
    )
    y_true = bundle["y_test"].values
    y_pred = bundle["results"][inspect_model]["y_pred"]
    residuals = y_true - y_pred

    rng = np.random.default_rng(42)
    s_idx = rng.choice(len(y_true), size=min(2000, len(y_true)), replace=False)

    c_d1, c_d2 = st.columns(2)
    with c_d1:
        fig_ap, ax_ap = plt.subplots(figsize=(6, 4))
        ax_ap.scatter(y_true[s_idx], y_pred[s_idx], alpha=0.35, s=14, color="#264653")
        lim = float(max(y_true[s_idx].max(), y_pred[s_idx].max()))
        ax_ap.plot([0, lim], [0, lim], "r--", linewidth=1.2, label="Garis Ideal")
        ax_ap.set_xlabel("Actual pm2.5")
        ax_ap.set_ylabel("Predicted pm2.5")
        ax_ap.set_title(f"Actual vs Predicted ({inspect_model})")
        ax_ap.legend()
        st.pyplot(fig_ap)
        plt.close(fig_ap)

    with c_d2:
        fig_res, ax_res = plt.subplots(figsize=(6, 4))
        ax_res.scatter(y_pred[s_idx], residuals[s_idx], alpha=0.3, s=14, color="#E76F51")
        ax_res.axhline(0, color="black", linestyle="--", linewidth=1)
        ax_res.set_xlabel("Predicted pm2.5")
        ax_res.set_ylabel("Residual (Actual - Predicted)")
        ax_res.set_title(f"Residual Plot ({inspect_model})")
        st.pyplot(fig_res)
        plt.close(fig_res)


def page_predict_single():
    st.title("Prediksi Satu Kondisi")
    split_mode, test_ratio, use_pca_model, n_pca_components = get_model_config()
    active_tuning = st.session_state.get("run_tuning", False)

    with st.spinner("Menyiapkan model terbaik..."):
        bundle = fit_all_models(
            raw_df, split_mode, test_ratio, use_pca_model, n_pca_components, run_tuning=active_tuning
        )
    best_name = bundle["best_model_name"]
    best_pipeline = bundle["pipelines"][best_name]
    st.caption(
        f"Model aktif: **{best_name}** | MAE: {bundle['results'][best_name]['MAE']:.2f} | "
        f"R²: {bundle['results'][best_name]['R2']:.4f}"
    )

    with st.form("single_pred_form"):
        i1, i2, i3 = st.columns(3)
        with i1:
            month = st.number_input("Bulan (1–12)", min_value=1, max_value=12, value=12)
            day = st.number_input("Tanggal (1–31)", min_value=1, max_value=31, value=15)
            hour = st.number_input("Jam (0–23)", min_value=0, max_value=23, value=20)
            cbwd = st.selectbox("Arah Angin (cbwd)", options=["SE", "NW", "NE", "cv"])
        with i2:
            dewp = st.number_input("Titik Embun / DEWP (°C)", value=-5.0, step=1.0)
            temp = st.number_input("Suhu / TEMP (°C)", value=2.0, step=1.0)
            pres = st.number_input("Tekanan / PRES (hPa)", value=1020.0, step=1.0)
        with i3:
            iws = st.number_input("Kecepatan Angin Kumulatif / Iws (m/s)", min_value=0.0, value=5.0, step=1.0)
            is_snow = st.number_input("Akumulasi Jam Salju / Is", min_value=0, value=0)
            ir_rain = st.number_input("Akumulasi Jam Hujan / Ir", min_value=0, value=0)
        submitted = st.form_submit_button("Prediksi PM2.5", type="primary")

    if submitted:
        row_df = pd.DataFrame(
            [
                {
                    "month": month,
                    "day": day,
                    "hour": hour,
                    "DEWP": dewp,
                    "TEMP": temp,
                    "PRES": pres,
                    "cbwd": cbwd,
                    "Iws": iws,
                    "Is": is_snow,
                    "Ir": ir_rain,
                }
            ]
        )
        pred_df = validate_and_predict_batch(best_pipeline, row_df)
        pred_val = float(pred_df.loc[0, "Prediksi_PM2.5"])
        category = str(pred_df.loc[0, "Kategori_Kualitas_Udara"])

        r1, r2 = st.columns(2)
        r1.metric("Prediksi Konsentrasi PM2.5", f"{pred_val:.2f} µg/m³")
        r2.metric("Kategori Kualitas Udara", category)


def page_predict_batch():
    st.title("Prediksi Massal (CSV)")
    split_mode, test_ratio, use_pca_model, n_pca_components = get_model_config()
    active_tuning = st.session_state.get("run_tuning", False)

    with st.spinner("Menyiapkan model terbaik..."):
        bundle = fit_all_models(
            raw_df, split_mode, test_ratio, use_pca_model, n_pca_components, run_tuning=active_tuning
        )
    best_name = bundle["best_model_name"]
    best_pipeline = bundle["pipelines"][best_name]
    st.caption(
        f"Model aktif: **{best_name}** | MAE: {bundle['results'][best_name]['MAE']:.2f} | "
        f"R²: {bundle['results'][best_name]['R2']:.4f}"
    )

    template_cols = ["month", "day", "hour", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]
    st.download_button(
        label="Unduh Template CSV",
        data=raw_df[template_cols].head(5).to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_pm25.csv",
        mime="text/csv",
    )

    uploaded_batch = st.file_uploader("Unggah file CSV untuk prediksi massal", type=["csv"])
    if uploaded_batch is not None:
        try:
            batch_in = pd.read_csv(uploaded_batch)
            batch_out = validate_and_predict_batch(best_pipeline, batch_in)
            st.success(f"Prediksi massal selesai untuk {len(batch_out):,} baris.")
            st.dataframe(batch_out.head(50), use_container_width=True)
            st.download_button(
                label="Unduh Hasil Prediksi CSV",
                data=batch_out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_pm25.csv",
                mime="text/csv",
            )
        except ValueError as err:
            st.error(str(err))


def page_conclusion():
    st.title("Kesimpulan & Saran")
    split_mode, test_ratio, use_pca_model, n_pca_components = get_model_config()
    active_tuning = st.session_state.get("run_tuning", False)

    bundle = fit_all_models(
        raw_df, split_mode, test_ratio, use_pca_model, n_pca_components, run_tuning=active_tuning
    )
    best_name = bundle["best_model_name"]
    best_res = bundle["results"][best_name]
    lin_res = bundle["results"]["LinearRegression"]

    st.subheader("Kesimpulan Utama")
    st.markdown(
        f"1. **Kualitas Data:** Dataset berisi **43.824 observasi** (2010–2014) tanpa duplikat, dengan **2.067 missing values (4,72%)** yang seluruhnya berada pada kolom target `pm2.5`.\n"
        f"2. **Pola Kualitas Udara:** Rata-rata konsentrasi `pm2.5` mencapai **{raw_df[TARGET_COL].mean():.2f} µg/m³** dengan variasi musiman dan arah angin yang kuat (`NW` rata-rata `70,13`, `NE` `90,18`, `SE` `110,82`, dan `cv` `126,15` µg/m³).\n"
        f"3. **Performa Model:** Dengan skema `{split_mode}`, baseline `LinearRegression` menghasilkan **MAE = {lin_res['MAE']:.2f}**, **RMSE = {lin_res['RMSE']:.2f}**, dan **R² = {lin_res['R2']:.4f}**. Model terbaik pada konfigurasi saat ini adalah **{best_name}** dengan **MAE = {best_res['MAE']:.2f}**, **RMSE = {best_res['RMSE']:.2f}**, dan **R² = {best_res['R2']:.4f}**.\n"
        "4. **Reduksi Dimensi & Optimasi:** PCA membutuhkan 8 komponen untuk mempertahankan ≥90% variansi dari 11 fitur numerik siklikal. Optimasi `RandomizedSearchCV` dengan `TimeSeriesSplit` menjaga peningkatan performa tanpa melanggar urutan waktu."
    )

    st.subheader("Keterbatasan & Saran Pengembangan")
    st.markdown(
        "- **Penambahan Fitur Lag & Rolling Statistics:** Prediksi polusi per jam akan lebih akurat apabila menyertakan nilai historis `pm2.5` (misalnya `lag_1`, `lag_6`, `lag_24`, dan `rolling_mean_24h`).\n"
        "- **Eksplorasi Model Time Series Lanjutan:** Pertimbangkan `LightGBM`, `XGBoost`, atau model sequence (`LSTM`/`GRU`) untuk menangkap dependensi temporal jangka panjang.\n"
        "- **Integrasi Data Eksternal:** Menggabungkan variabel polutan pendukung (SO₂, NO₂, CO, O₃) serta data aktivitas lalu lintas/industri dapat menurunkan error pada puncak polusi ekstrem."
    )


# ==================== NAVIGASI SIDEBAR TERKELOMPOK ====================
nav = st.navigation(
    {
        "Pengantar": [
            st.Page(page_beranda, title="Beranda", icon=":material/home:", default=True),
            st.Page(page_dataset, title="Tentang Dataset", icon=":material/database:"),
            st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
        ],
        "Pengolahan & Model": [
            st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:"),
            st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:"),
            st.Page(page_optimization, title="Teknik Optimasi (HGBR)", icon=":material/auto_fix_high:"),
            st.Page(page_modeling, title="Modelling & Evaluasi", icon=":material/model_training:"),
        ],
        "Penerapan": [
            st.Page(page_predict_single, title="Prediksi Satu Kondisi", icon=":material/air:"),
            st.Page(page_predict_batch, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
            st.Page(page_conclusion, title="Kesimpulan & Saran", icon=":material/check_circle:"),
        ],
    }
)

# Footer identitas di bagian bawah sidebar
with st.sidebar:
    st.divider()
    st.caption(
        "**Tugas Machine Learning**  \n"
        "Air Quality (Beijing PM2.5)  \n\n"
        "Dibuat oleh:  \n"
        "**Rasyid Akmal (241011403051)**"
    )

nav.run()