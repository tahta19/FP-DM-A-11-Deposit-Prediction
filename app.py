import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score

st.set_page_config(
    page_title="Telemarketing Deposit Prediction | FP Data Mining",
    page_icon="📊",
    layout="wide"
)

RAW_DATA_PATH = "FP-DM-A-11-DATASET.csv"

@st.cache_data
def load_raw_data(path):
    try:
        df = pd.read_csv(path, sep=None, engine="python")
        return df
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

st.title("📊 Prediksi Keberhasilan Telemarketing Deposito Berjangka")
st.caption("Final Project Data Mining — Klasifikasi Imbalanced Data (Random Forest + SMOTE + Hyperparameter Tuning)")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Exploratory Data Analysis (EDA)",
    "2️⃣ Komparasi Skenario & Evaluasi Model",
    "3️⃣ Simulasi Prediksi & Threshold Tuning"
])

# TAB 1: EXPLORATORY DATA ANALYSIS (EDA)
with tab1:
    st.subheader("Profil & Eksplorasi Dataset Mentah")
    if df_raw is None:
        st.warning(f"File dataset mentah `{RAW_DATA_PATH}` tidak ditemukan di folder aplikasi. Pastikan nama file sesuai untuk menampilkan EDA lengkap.")
    else:
        target_col = "y" if "y" in df_raw.columns else df_raw.columns[-1]
        total_rows, total_cols = df_raw.shape
        class_counts = df_raw[target_col].value_counts()
        maj_count = class_counts.iloc[0]
        min_count = class_counts.iloc[1]
        imbalance_ratio = maj_count / min_count

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Observasi", f"{total_rows:,}")
        c2.metric("Jumlah Fitur Awal", f"{total_cols}")
        c3.metric("Proporsi Minoritas (Yes)", f"{(min_count / total_rows) * 100:.2f}%")
        c4.metric("Imbalance Ratio (IR)", f"{imbalance_ratio:.2f} : 1")

        st.markdown("---")
        col_left, col_right = st.columns([1, 1.3])

        with col_left:
            st.markdown("**Distribusi Kelas Target (`y`)**")
            fig_imb, ax_imb = plt.subplots(figsize=(5, 3.8))
            sns.barplot(x=class_counts.index.astype(str), y=class_counts.values, palette=["#3b528b", "#21918c"], ax=ax_imb)
            for p in ax_imb.patches:
                ax_imb.annotate(f"{int(p.get_height()):,}\n({p.get_height()/total_rows*100:.1f}%)",
                                (p.get_x() + p.get_width() / 2., p.get_height()),
                                ha="center", va="bottom", fontsize=9)
            ax_imb.set_ylim(0, maj_count * 1.18)
            ax_imb.set_ylabel("Jumlah Nasabah")
            ax_imb.set_xlabel("Berlangganan Deposito?")
            st.pyplot(fig_imb)

        with col_right:
            st.markdown("**Cuplikan Data Mentah (10 Baris Pertama)**")
            st.dataframe(df_raw.head(10), use_container_width=True, height=290)

        st.markdown("---")
        st.markdown("**Eksplorasi Hubungan Fitur Terhadap Target**")
        cat_cols = df_raw.select_dtypes(include=["object", "category"]).columns.drop(target_col, errors="ignore").tolist()
        num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()

        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            if cat_cols:
                sel_cat = st.selectbox("Pilih Fitur Kategorikal:", cat_cols, index=0)
                ct = pd.crosstab(df_raw[sel_cat], df_raw[target_col], normalize="index") * 100
                fig_cat, ax_cat = plt.subplots(figsize=(6, 4))
                ct.plot(kind="bar", stacked=True, color=["#3b528b", "#21918c"], ax=ax_cat)
                ax_cat.set_ylabel("Persentase (%)")
                ax_cat.set_title(f"Proporsi Target Berdasarkan {sel_cat}")
                ax_cat.legend(title=target_col, loc="upper right")
                plt.xticks(rotation=35, ha="right")
                st.pyplot(fig_cat)

        with exp_c2:
            if num_cols:
                sel_num = st.selectbox("Pilih Fitur Numerik:", num_cols, index=0)
                fig_num, ax_num = plt.subplots(figsize=(6, 4))
                sns.boxplot(data=df_raw, x=target_col, y=sel_num, palette=["#3b528b", "#21918c"], ax=ax_num)
                ax_num.set_title(f"Distribusi {sel_num} Berdasarkan Target")
                st.pyplot(fig_num)

# TAB 2: KOMPARASI SKENARIO & EVALUASI MODEL
with tab2:
    st.subheader("Perbandingan Performa Skenario 1 – 4 (Train vs Test)")
    st.dataframe(
        df_comp.style.highlight_max(subset=["Test F1 (Yes)", "ROC-AUC"], color="#d1fae5"),
        use_container_width=True
    )

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown("**Komparasi Train F1, Test F1, dan ROC-AUC**")
        metrics_plot = ["Train F1 (Yes)", "Test F1 (Yes)", "ROC-AUC"]
        df_melt = df_comp.melt(id_vars="Skenario", value_vars=metrics_plot, var_name="Metrik", value_name="Skor")
        fig_bar, ax_bar = plt.subplots(figsize=(6.5, 4.5))
        sns.barplot(data=df_melt, x="Metrik", y="Skor", hue="Skenario", palette="viridis", ax=ax_bar)
        for container in ax_bar.containers:
            ax_bar.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
        ax_bar.set_ylim(0, 1.15)
        ax_bar.legend(loc="upper right", fontsize=8)
        st.pyplot(fig_bar)

    with col_g2:
        st.markdown("**Perbandingan ROC Curve (Skenario 1 – 4)**")
        fig_roc, ax_roc = plt.subplots(figsize=(6.5, 4.5))
        for name, (fpr, tpr, auc_score) in artifacts["roc_curves"].items():
            ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_score:.4f})")
        ax_roc.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_roc.grid(alpha=0.25)
        st.pyplot(fig_roc)

    st.markdown("---")
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        st.markdown("**Confusion Matrix per Skenario**")
        sel_scen = st.selectbox("Pilih Skenario Model:", list(artifacts["confusion_matrices"].keys()), index=3)
        cm = artifacts["confusion_matrices"][sel_scen]
        fig_cm, ax_cm = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No (0)", "Yes (1)"], yticklabels=["No (0)", "Yes (1)"], ax=ax_cm)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        ax_cm.set_title(sel_scen)
        st.pyplot(fig_cm)

    with col_b2:
        st.markdown("**Top 15 Feature Importances (Model Final)**")
        feat_imp = pd.Series(artifacts["feature_importances"], index=artifacts["feature_names"]).sort_values(ascending=False).head(15)
        fig_fi, ax_fi = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="viridis", ax=ax_fi)
        ax_fi.set_xlabel("Importance Score")
        st.pyplot(fig_fi)

# TAB 3: SIMULASI PREDIKSI & THRESHOLD TUNING
with tab3:
    st.subheader("1. Optimasi Probability Threshold (Implikasi Strategi Bisnis)")
    st.write("Geser ambang batas probabilitas untuk menyesuaikan strategi tim *telemarketing* antara **efisiensi biaya telepon (Precision tinggi)** atau **maksimalisasi akuisisi nasabah (Recall tinggi)**.")

    thresh = st.slider("Probability Threshold:", min_value=0.10, max_value=0.90, value=0.50, step=0.01)
    y_test_arr = artifacts["y_test"]
    y_prob_arr = artifacts["y_prob_final"]
    y_pred_thresh = (y_prob_arr >= thresh).astype(int)

    acc_t = accuracy_score(y_test_arr, y_pred_thresh)
    prec_t, rec_t, f1_t, _ = precision_recall_fscore_support(y_test_arr, y_pred_thresh, pos_label=1, average="binary", zero_division=0)
    total_called = int(y_pred_thresh.sum())
    actual_buyers_caught = int(((y_pred_thresh == 1) & (y_test_arr == 1)).sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision (Yes)", f"{prec_t:.4f}")
    m2.metric("Recall (Yes)", f"{rec_t:.4f}")
    m3.metric("F1-Score (Yes)", f"{f1_t:.4f}")
    m4.metric("Nasabah Ditelepon", f"{total_called:,} / {len(y_test_arr):,}")
    m5.metric("Nasabah Yes Tertangkap", f"{actual_buyers_caught} / {int(y_test_arr.sum())}")

    st.markdown("---")
    st.subheader("2. Simulasi Prediksi Individual Nasabah (Model Final)")
    X_sample = artifacts["X_test_sample"].copy()
    sample_idx = st.number_input("Pilih Indeks Profil Sampel Data Uji (0 – 199):", min_value=0, max_value=len(X_sample)-1, value=0, step=1)

    row_input = X_sample.iloc[[sample_idx]].copy()

    st.markdown("**Sesuaikan Nilai Fitur Utama (Opsional untuk Simulasi What-If):**")
    top_features = pd.Series(artifacts["feature_importances"], index=artifacts["feature_names"]).sort_values(ascending=False).head(4).index.tolist()
    sim_cols = st.columns(len(top_features))

    for i, feat in enumerate(top_features):
        min_v = float(X_sample[feat].min())
        max_v = float(X_sample[feat].max())
        cur_v = float(row_input[feat].values[0])
        if min_v < max_v:
            new_v = sim_cols[i].slider(f"{feat}", min_value=min_v, max_value=max_v, value=cur_v)
            row_input[feat] = new_v
        else:
            sim_cols[i].text_input(f"{feat}", value=str(cur_v), disabled=True)

    prob_yes = float(model.predict_proba(row_input)[0, 1])
    pred_label = "YES (Berpotensi Berlangganan)" if prob_yes >= thresh else "NO (Cenderung Menolak)"

    res_c1, res_c2 = st.columns([1, 2])
    res_c1.metric("Probabilitas Yes", f"{prob_yes * 100:.2f}%")
    if prob_yes >= thresh:
        res_c2.success(f"**Keputusan Model (Threshold {thresh:.2f}):** {pred_label} — Prioritaskan untuk dihubungi tim telemarketing.")
    else:
        res_c2.info(f"**Keputusan Model (Threshold {thresh:.2f}):** {pred_label} — Prioritas rendah.")