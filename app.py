import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

st.set_page_config(
    page_title="Telemarketing Deposit Prediction | FP Data Mining",
    page_icon="📊",
    layout="wide"
)

RAW_DATA_PATH = "FP-DM-A-11-DATASET.csv"

@st.cache_data
def load_raw_data(path):
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return None

@st.cache_data
def load_comparison():
    return pd.read_csv("hasil_perbandingan.csv")

@st.cache_resource
def load_model_and_artifacts():
    model = joblib.load("best_rf_smote.pkl")
    artifacts = joblib.load("streamlit_artifacts.pkl")
    return model, artifacts

df_raw = load_raw_data(RAW_DATA_PATH)
df_comp = load_comparison()
model, artifacts = load_model_and_artifacts()

# Hitung mean & std dari dataset mentah untuk konversi otomatis Nilai Asli <-> StandardScaler
scaler_stats = {}
if df_raw is not None:
    for col in df_raw.select_dtypes(include=[np.number]).columns:
        mean_val = float(df_raw[col].mean())
        std_val = float(df_raw[col].std(ddof=0))
        scaler_stats[col] = (mean_val, std_val if std_val > 0 else 1.0)

def to_scaled(col_name, raw_val):
    if col_name in scaler_stats:
        m, s = scaler_stats[col_name]
        return (raw_val - m) / s
    return raw_val

def to_raw(col_name, scaled_val):
    if col_name in scaler_stats:
        m, s = scaler_stats[col_name]
        return (scaled_val * s) + m
    return scaled_val

st.title("📊 Prediksi Keberhasilan Telemarketing Deposito Berjangka")
st.caption("Final Project Data Mining — Klasifikasi Imbalanced Data (Random Forest + SMOTE + Hyperparameter Tuning)")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Exploratory Data Analysis (EDA)",
    "2️⃣ Komparasi Skenario & Evaluasi Model",
    "3️⃣ Simulasi Prediksi & Threshold Tuning"
])

# ==========================================
# TAB 1: EXPLORATORY DATA ANALYSIS (PLOTLY)
# ==========================================
with tab1:
    st.subheader("Profil & Eksplorasi Dataset Mentah")
    if df_raw is None:
        st.warning(f"File dataset mentah `{RAW_DATA_PATH}` tidak ditemukan di folder aplikasi.")
    else:
        target_col = "y" if "y" in df_raw.columns else df_raw.columns[-1]
        total_rows, total_cols = df_raw.shape
        class_counts = df_raw[target_col].value_counts()
        maj_count, min_count = class_counts.iloc[0], class_counts.iloc[1]
        imbalance_ratio = maj_count / min_count

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Observasi", f"{total_rows:,}")
        c2.metric("Jumlah Fitur Awal", f"{total_cols}")
        c3.metric("Proporsi Minoritas (Yes)", f"{(min_count / total_rows) * 100:.2f}%")
        c4.metric("Imbalance Ratio (IR)", f"{imbalance_ratio:.2f} : 1")

        st.markdown("---")
        col_left, col_right = st.columns([1, 1.35])

        with col_left:
            df_target_plot = pd.DataFrame({
                "Status": class_counts.index.astype(str),
                "Jumlah": class_counts.values,
                "Persentase": [f"{v / total_rows * 100:.1f}%" for v in class_counts.values]
            })
            fig_imb = px.bar(
                df_target_plot, x="Status", y="Jumlah", text="Persentase",
                color="Status", color_discrete_sequence=["#3b528b", "#21918c"],
                title="Distribusi Kelas Target (Imbalanced Data)"
            )
            fig_imb.update_traces(textposition="outside")
            fig_imb.update_layout(showlegend=False, yaxis_range=[0, maj_count * 1.18], height=370)
            st.plotly_chart(fig_imb, use_container_width=True)

        with col_right:
            st.markdown("**Cuplikan Dataset Mentah (10 Baris Pertama)**")
            st.dataframe(df_raw.head(10), use_container_width=True, height=325)

        st.markdown("---")
        st.markdown("**Eksplorasi Interaktif Fitur Terhadap Keputusan Deposito**")
        cat_cols = df_raw.select_dtypes(include=["object", "category"]).columns.drop(target_col, errors="ignore").tolist()
        num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()

        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            if cat_cols:
                sel_cat = st.selectbox("Pilih Fitur Kategorikal:", cat_cols, index=0)
                ct = pd.crosstab(df_raw[sel_cat], df_raw[target_col], normalize="index").reset_index()
                ct_melt = ct.melt(id_vars=sel_cat, var_name="Target", value_name="Proporsi")
                ct_melt["Proporsi (%)"] = (ct_melt["Proporsi"] * 100).round(2)
                fig_cat = px.bar(
                    ct_melt, x=sel_cat, y="Proporsi (%)", color="Target",
                    barmode="stack", color_discrete_sequence=["#3b528b", "#21918c"],
                    title=f"Proporsi Keberhasilan Berdasarkan {sel_cat}"
                )
                fig_cat.update_layout(height=400)
                st.plotly_chart(fig_cat, use_container_width=True)

        with exp_c2:
            if num_cols:
                sel_num = st.selectbox("Pilih Fitur Numerik:", num_cols, index=0)
                fig_num = px.box(
                    df_raw, x=target_col, y=sel_num, color=target_col,
                    color_discrete_sequence=["#3b528b", "#21918c"],
                    title=f"Sebaran Nilai {sel_num} Berdasarkan Target"
                )
                fig_num.update_layout(showlegend=False, height=400)
                st.plotly_chart(fig_num, use_container_width=True)

# ==========================================
# TAB 2: KOMPARASI SKENARIO & EVALUASI (PLOTLY)
# ==========================================
with tab2:
    st.subheader("Perbandingan Performa Skenario 1 – 4 (Train vs Test)")
    st.dataframe(
        df_comp.style.highlight_max(subset=["Test F1 (Yes)", "ROC-AUC"], color="#d1fae5"),
        use_container_width=True
    )

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        metrics_plot = ["Train F1 (Yes)", "Test F1 (Yes)", "ROC-AUC"]
        df_melt = df_comp.melt(id_vars="Skenario", value_vars=metrics_plot, var_name="Metrik", value_name="Skor")
        fig_bar = px.bar(
            df_melt, x="Metrik", y="Skor", color="Skenario", barmode="group",
            text_auto=".3f", color_discrete_sequence=px.colors.qualitative.Vivid,
            title="Komparasi Train F1, Test F1, dan ROC-AUC"
        )
        fig_bar.update_layout(yaxis_range=[0, 1.15], height=430, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_g2:
        fig_roc = go.Figure()
        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]
        for idx, (name, (fpr, tpr, auc_score)) in enumerate(artifacts["roc_curves"].items()):
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{name} (AUC = {auc_score:.4f})",
                line=dict(width=2.5, color=colors[idx % len(colors)])
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random Guess",
            line=dict(dash="dash", color="gray")
        ))
        fig_roc.update_layout(
            title="Perbandingan Kurva ROC (Skenario 1 – 4)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=430,
            legend=dict(orientation="h", y=-0.2)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("---")
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        sel_scen = st.selectbox("Pilih Skenario untuk Confusion Matrix:", list(artifacts["confusion_matrices"].keys()), index=3)
        cm = artifacts["confusion_matrices"][sel_scen]
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            x=["Prediksi: No (0)", "Prediksi: Yes (1)"],
            y=["Aktual: No (0)", "Aktual: Yes (1)"],
            title=f"Confusion Matrix — {sel_scen}"
        )
        fig_cm.update_layout(height=420, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_b2:
        feat_imp = pd.Series(artifacts["feature_importances"], index=artifacts["feature_names"]).sort_values(ascending=True).tail(15)
        df_fi = pd.DataFrame({"Fitur": feat_imp.index, "Importance": feat_imp.values})
        fig_fi = px.bar(
            df_fi, x="Importance", y="Fitur", orientation="h",
            text_auto=".3f", color="Importance", color_continuous_scale="Tealgrn",
            title="Top 15 Fitur Paling Berpengaruh (Model Final)"
        )
        fig_fi.update_layout(height=450, coloraxis_showscale=False)
        st.plotly_chart(fig_fi, use_container_width=True)

# ==========================================
# TAB 3: SIMULASI PREDIKSI (NILAI ASLI & USER-FRIENDLY)
# ==========================================
with tab3:
    st.subheader("1. Optimasi Probability Threshold (Strategi Operasional Telemarketing)")
    st.write("Geser ambang batas probabilitas untuk melihat dampaknya terhadap ketepatan panggilan (**Precision**) dan jumlah calon nasabah yang tertangkap (**Recall**).")

    thresh = st.slider("Ambang Batas Probabilitas (Threshold):", min_value=0.10, max_value=0.90, value=0.50, step=0.01)
    y_test_arr = artifacts["y_test"]
    y_prob_arr = artifacts["y_prob_final"]
    y_pred_thresh = (y_prob_arr >= thresh).astype(int)

    prec_t, rec_t, f1_t, _ = precision_recall_fscore_support(y_test_arr, y_pred_thresh, pos_label=1, average="binary", zero_division=0)
    total_called = int(y_pred_thresh.sum())
    actual_buyers_caught = int(((y_pred_thresh == 1) & (y_test_arr == 1)).sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision (Ketepatan)", f"{prec_t * 100:.1f}%")
    m2.metric("Recall (Cakupan Yes)", f"{rec_t * 100:.1f}%")
    m3.metric("F1-Score (Yes)", f"{f1_t:.4f}")
    m4.metric("Nasabah Ditelepon", f"{total_called:,} orang")
    m5.metric("Nasabah Yes Tertangkap", f"{actual_buyers_caught} / {int(y_test_arr.sum())}")

    st.markdown("---")
    st.subheader("2. Simulasi Prediksi Profil Nasabah (Skala Nilai Asli)")
    st.caption("Pilih profil dasar dari data uji lalu sesuaikan parameter nasabah, strategi panggilan, dan indikator ekonomi dalam satuan asli.")

    X_sample = artifacts["X_test_sample"].copy()
    sample_idx = st.selectbox(
        "Pilih Profil Dasar Nasabah Uji:",
        options=list(range(len(X_sample))),
        format_func=lambda i: f"Nasabah Uji #{i+1}"
    )

    row_input = X_sample.iloc[[sample_idx]].copy()

    col_p1, col_p2, col_p3 = st.columns(3)

    with col_p1:
        st.markdown("**👤 Profil Demografis & Riwayat**")
        raw_age = int(round(to_raw("age", float(row_input["age"].values[0]))))
        in_age = st.slider("Usia Nasabah (Tahun)", min_value=18, max_value=95, value=max(18, min(95, raw_age)))
        row_input["age"] = to_scaled("age", in_age)

        if "education" in row_input.columns:
            cur_edu = int(round(float(row_input["education"].values[0])))
            edu_map = {
                0: "Tidak Sekolah / Dasar",
                1: "SMP (Basic 6y)",
                2: "SMP/SMA Awal (Basic 9y)",
                3: "SMA (High School)",
                4: "Kursus Profesional",
                5: "Sarjana (University Degree)"
            }
            valid_edu = cur_edu if cur_edu in edu_map else 3
            in_edu = st.selectbox("Tingkat Pendidikan", options=list(edu_map.keys()), format_func=lambda k: edu_map[k], index=list(edu_map.keys()).index(valid_edu))
            row_input["education"] = in_edu

        if "poutcome_success" in row_input.columns:
            cur_pout = bool(round(float(row_input["poutcome_success"].values[0])) == 1)
            in_pout = st.checkbox("Pernah Sukses di Kampanye Sebelumnya", value=cur_pout)
            row_input["poutcome_success"] = 1 if in_pout else 0

    with col_p2:
        st.markdown("**📞 Strategi & Kanal Komunikasi**")
        raw_camp = int(round(to_raw("campaign", float(row_input["campaign"].values[0]))))
        in_camp = st.slider("Jumlah Panggilan di Kampanye Ini (Kali)", min_value=1, max_value=30, value=max(1, min(30, raw_camp)))
        row_input["campaign"] = to_scaled("campaign", in_camp)

        if "contact_telephone" in row_input.columns:
            cur_tel = int(round(float(row_input["contact_telephone"].values[0])))
            in_contact = st.radio(
                "Jenis Nomor Kontak",
                options=["Seluler (Cellular)", "Telepon Rumah (Telephone)"],
                index=1 if cur_tel == 1 else 0
            )
            row_input["contact_telephone"] = 1 if "Telephone" in in_contact else 0

        if "is_previously_contacted" in row_input.columns:
            cur_prev = bool(round(float(row_input["is_previously_contacted"].values[0])) == 1)
            in_prev = st.checkbox("Pernah Dihubungi Sebelum Kampanye Ini", value=cur_prev)
            row_input["is_previously_contacted"] = 1 if in_prev else 0

    with col_p3:
        st.markdown("**📈 Kondisi Makroekonomi**")
        raw_eur = float(to_raw("euribor3m", float(row_input["euribor3m"].values[0])))
        in_eur = st.slider("Suku Bunga Euribor 3 Bulan (%)", min_value=0.60, max_value=5.10, value=round(max(0.60, min(5.10, raw_eur)), 2), step=0.05)
        row_input["euribor3m"] = to_scaled("euribor3m", in_eur)

        raw_conf = float(to_raw("cons.conf.idx", float(row_input["cons.conf.idx"].values[0])))
        in_conf = st.slider("Indeks Kepercayaan Konsumen", min_value=-51.0, max_value=-26.0, value=round(max(-51.0, min(-26.0, raw_conf)), 1), step=0.5)
        row_input["cons.conf.idx"] = to_scaled("cons.conf.idx", in_conf)

        if "cons.price.idx" in row_input.columns:
            raw_price = float(to_raw("cons.price.idx", float(row_input["cons.price.idx"].values[0])))
            in_price = st.slider("Indeks Harga Konsumen (CPI)", min_value=92.0, max_value=95.0, value=round(max(92.0, min(95.0, raw_price)), 2), step=0.05)
            row_input["cons.price.idx"] = to_scaled("cons.price.idx", in_price)

    prob_yes = float(model.predict_proba(row_input)[0, 1])

    st.markdown("---")
    res_c1, res_c2 = st.columns([1, 2])

    with res_c1:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_yes * 100,
            number={"suffix": "%", "font": {"size": 32}},
            title={"text": "Peluang Berlangganan (Yes)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#21918c" if prob_yes >= thresh else "#3b528b"},
                "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.8, "value": thresh * 100}
            }
        ))
        fig_gauge.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with res_c2:
        st.markdown("### Hasil Keputusan & Rekomendasi Tindakan")
        if prob_yes >= thresh:
            st.success(f"**REKOMENDASI: HUBUNGI NASABAH (YES)** — Probabilitas **{prob_yes*100:.2f}%** melampaui ambang batas **{thresh*100:.0f}%**.")
            st.write("Nasabah ini memiliki kecenderungan tinggi untuk membuka deposito berjangka. Prioritaskan penjadwalan panggilan oleh agen *telemarketing*.")
        else:
            st.info(f"**REKOMENDASI: TUNDA / PRIORITAS RENDAH (NO)** — Probabilitas **{prob_yes*100:.2f}%** berada di bawah ambang batas **{thresh*100:.0f}%**.")
            st.write("Probabilitas konversi rendah. Mengalihkan panggilan ke nasabah berpeluang lebih tinggi akan menghemat waktu dan biaya operasional kampanye.")