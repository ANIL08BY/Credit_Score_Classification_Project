import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

# Sayfa yapılandırması
st.set_page_config(
    page_title="Credit Score Classification",
    page_icon="💳",
    layout="wide"
)

# Hugging Face Model Hub ve yerel klasör ayarları
HF_REPO_ID = os.getenv("HF_REPO_ID", "Anl08By/Credit_Score_Classification_Project")
MODEL_DIR = "models_credit"

MODEL_OPTIONS = {
    "Random Forest (Önerilen - En Yüksek Başarı)": "RandomForestClassifier.pkl",
    "CatBoost Classifier": "CatBoostClassifier.pkl",
    "XGBoost Classifier": "XGBClassifier.pkl",
    "Gradient Boosting Classifier": "GradientBoostingClassifier.pkl",
    "K-Nearest Neighbors (KNN)": "KNeighborsClassifier.pkl",
    "Decision Tree Classifier": "DecisionTreeClassifier.pkl",
    "Logistic Regression": "LogisticRegression.pkl",
    "AdaBoost Classifier": "AdaBoostClassifier.pkl",
    "Gaussian Naive Bayes": "GaussianNB.pkl",
    "Bernoulli Naive Bayes": "BernoulliNB.pkl",
    "Yapay Sinir Ağı (ANN - Deep Learning)": "ann_model.keras",
}


def get_asset_path(filename: str) -> str:
    """Dosya yerelde varsa yerel yolu döner, yoksa Hugging Face Hub'dan indirir."""
    local_path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(local_path):
        return local_path

    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{MODEL_DIR}/{filename}")


@st.cache_resource
def load_preprocessors():
    """Ölçeklendirici, etiket kodlayıcı ve özellik şemasını belleğe yükler."""
    scaler = joblib.load(get_asset_path("scaler.pkl"))
    label_encoder = joblib.load(get_asset_path("label_encoder.pkl"))
    feature_cols = joblib.load(get_asset_path("features.pkl"))
    return scaler, label_encoder, feature_cols


@st.cache_resource
def load_selected_model(model_filename: str):
    """Seçilen ML (.pkl) veya Derin Öğrenme (.keras) modelini yükler."""
    model_path = get_asset_path(model_filename)
    if model_filename.endswith(".keras"):
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)


def prepare_input_features(raw_input: dict, feature_cols: list, scaler) -> np.ndarray:
    """Kullanıcı girdilerini eğitim şemasına (One-Hot + StandardScaler) dönüştürür."""
    input_df = pd.DataFrame([raw_input])
    input_encoded = pd.get_dummies(input_df)
    input_aligned = input_encoded.reindex(columns=feature_cols, fill_value=0)
    return scaler.transform(input_aligned)


# Başlık ve Açıklama
st.title("💳 Kredi Skoru Sınıflandırma Sistemi")
st.markdown(
    "Müşterinin finansal profilini, borç yükünü ve ödeme alışkanlıklarını analiz ederek "
    "**Good**, **Standard** veya **Poor** kredi skoru dilimini tahmin eder."
)

# Yan Menü: Model Seçimi
st.sidebar.header("⚙️ Model Ayarları")
selected_model_label = st.sidebar.selectbox(
    "Tahmin Modelini Seçin",
    options=list(MODEL_OPTIONS.keys()),
    index=0
)
selected_model_file = MODEL_OPTIONS[selected_model_label]

st.sidebar.markdown("---")
st.sidebar.caption(f"📦 Hugging Face Repo: `{HF_REPO_ID}`")

# Ön işleme bileşenlerini yükle
try:
    scaler, label_encoder, feature_cols = load_preprocessors()
except Exception as err:
    st.error(
        f"Model ön işleme dosyaları yüklenemedi. Lütfen `{MODEL_DIR}/` klasörünün "
        f"veya `{HF_REPO_ID}` Hugging Face deposunun erişilebilir olduğundan emin olun.\n\n"
        f"Detay: {err}"
    )
    st.stop()

# Kullanıcı Girdi Formu
with st.form("credit_score_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Demografik ve Gelir Bilgileri")
        age = st.number_input("Yaş (Age)", min_value=14, max_value=100, value=33, step=1)
        occupation = st.selectbox(
            "Meslek (Occupation)",
            options=[
                "Scientist", "Engineer", "Developer", "Teacher", "Doctor",
                "Lawyer", "Accountant", "Architect", "Entrepreneur", "Manager",
                "Media_Manager", "Journalist", "Mechanic", "Musician", "Writer", "Unknown"
            ]
        )
        month = st.selectbox(
            "Kayıt Ayı (Month)",
            options=["January", "February", "March", "April", "May", "June", "July", "August"]
        )
        annual_income = st.number_input(
            "Yıllık Gelir ($ - Annual Income)",
            min_value=0.0, max_value=500000.0, value=50000.0, step=1000.0
        )
        monthly_inhand_salary = st.number_input(
            "Aylık Net Maaş ($ - Monthly Inhand Salary)",
            min_value=0.0, max_value=50000.0, value=4000.0, step=100.0
        )
        amount_invested_monthly = st.number_input(
            "Aylık Yatırım Tutarı ($ - Amount Invested Monthly)",
            min_value=0.0, max_value=10000.0, value=130.0, step=10.0
        )
        monthly_balance = st.number_input(
            "Aylık Kalan Bakiye ($ - Monthly Balance)",
            min_value=0.0, max_value=20000.0, value=340.0, step=10.0
        )

    with col2:
        st.subheader("🏦 Banka ve Kredi Portföyü")
        num_bank_accounts = st.number_input(
            "Banka Hesabı Sayısı", min_value=0, max_value=20, value=5, step=1
        )
        num_credit_card = st.number_input(
            "Kredi Kartı Sayısı", min_value=0, max_value=20, value=5, step=1
        )
        interest_rate = st.number_input(
            "Ortalama Faiz Oranı (%)", min_value=1, max_value=50, value=13, step=1
        )
        num_of_loan = st.number_input(
            "Aktif Kredi Sayısı", min_value=0, max_value=20, value=3, step=1
        )
        loan_type_count = st.number_input(
            "Kredi Türü Çeşitliliği (Loan Type Count)", min_value=0, max_value=9, value=3, step=1
        )
        credit_mix = st.selectbox(
            "Kredi Karması Kalitesi (Credit Mix)",
            options=["Standard", "Good", "Bad", "Unknown"]
        )
        changed_credit_limit = st.number_input(
            "Kredi Limiti Değişimi (%)", min_value=-10.0, max_value=40.0, value=9.4, step=0.5
        )
        credit_utilization_ratio = st.slider(
            "Kredi Kullanım Oranı (%)", min_value=0.0, max_value=100.0, value=32.3, step=0.1
        )

    with col3:
        st.subheader("📉 Borç ve Ödeme Davranışı")
        outstanding_debt = st.number_input(
            "Kalan Toplam Borç ($ - Outstanding Debt)",
            min_value=0.0, max_value=20000.0, value=1166.0, step=50.0
        )
        total_emi_per_month = st.number_input(
            "Aylık Kredi Taksit Tutarı ($ - Total EMI)",
            min_value=0.0, max_value=5000.0, value=70.0, step=10.0
        )
        delay_from_due_date = st.number_input(
            "Son Ödeme Tarihinden Ortalama Gecikme (Gün)",
            min_value=0, max_value=90, value=15, step=1
        )
        num_of_delayed_payment = st.number_input(
            "Geciken Ödeme Sayısı", min_value=0, max_value=50, value=10, step=1
        )
        num_credit_inquiries = st.number_input(
            "Kredi Sorgulama Sayısı", min_value=0, max_value=30, value=5, step=1
        )
        hist_col1, hist_col2 = st.columns(2)
        with hist_col1:
            history_years = st.number_input(
                "Kredi Geçmişi (Yıl)", min_value=0, max_value=40, value=18, step=1
            )
        with hist_col2:
            history_months = st.number_input(
                "Ek Ay", min_value=0, max_value=11, value=3, step=1
            )
        payment_of_min_amount = st.selectbox(
            "Asgari Tutar Ödemesi (Payment of Min Amount)",
            options=["No", "Yes", "Unknown"]
        )
        payment_behaviour = st.selectbox(
            "Harcama ve Ödeme Davranışı",
            options=[
                "Low_spent_Small_value_payments",
                "Low_spent_Medium_value_payments",
                "Low_spent_Large_value_payments",
                "High_spent_Small_value_payments",
                "High_spent_Medium_value_payments",
                "High_spent_Large_value_payments",
                "Unknown",
            ]
        )

    submitted = st.form_submit_button("🔍 Kredi Skorunu Tahmin Et", use_container_width=True)

if submitted:
    # Türetilmiş özellikler (Notebook Feature Engineering ile birebir aynı formüller)
    credit_history_total_months = float(history_years * 12 + history_months)
    debt_to_income_ratio = float(outstanding_debt / (annual_income + 1.0))

    raw_features = {
        "Month": month,
        "Age": float(age),
        "Occupation": occupation,
        "Annual_Income": float(annual_income),
        "Monthly_Inhand_Salary": float(monthly_inhand_salary),
        "Num_Bank_Accounts": float(num_bank_accounts),
        "Num_Credit_Card": float(num_credit_card),
        "Interest_Rate": float(interest_rate),
        "Num_of_Loan": float(num_of_loan),
        "Delay_from_due_date": int(delay_from_due_date),
        "Num_of_Delayed_Payment": float(num_of_delayed_payment),
        "Changed_Credit_Limit": float(changed_credit_limit),
        "Num_Credit_Inquiries": float(num_credit_inquiries),
        "Credit_Mix": credit_mix,
        "Outstanding_Debt": float(outstanding_debt),
        "Credit_Utilization_Ratio": float(credit_utilization_ratio),
        "Payment_of_Min_Amount": payment_of_min_amount,
        "Total_EMI_per_month": float(total_emi_per_month),
        "Amount_invested_monthly": float(amount_invested_monthly),
        "Payment_Behaviour": payment_behaviour,
        "Monthly_Balance": float(monthly_balance),
        "Credit_History_Months": credit_history_total_months,
        "Loan_Type_Count": int(loan_type_count),
        "Debt_to_Income_Ratio": debt_to_income_ratio,
    }

    try:
        scaled_input = prepare_input_features(raw_features, feature_cols, scaler)
        model = load_selected_model(selected_model_file)

        probabilities = None
        if selected_model_file.endswith(".keras"):
            probs = model.predict(scaled_input, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            probabilities = probs
        else:
            pred_idx = int(np.ravel(model.predict(scaled_input))[0])
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(scaled_input)[0]

        pred_class = label_encoder.inverse_transform([pred_idx])[0]

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.subheader("📌 Tahmin Sonucu")
            if pred_class == "Good":
                st.success(f"### 🟢 Kredi Skoru: {pred_class} (İyi)")
                st.write("Müşterinin borç/gelir dengesi ve ödeme geçmişi düşük risk profiline işaret ediyor.")
            elif pred_class == "Standard":
                st.warning(f"### 🟡 Kredi Skoru: {pred_class} (Standart)")
                st.write("Müşteri orta düzey risk grubunda yer alıyor; standart kredi koşulları uygulanabilir.")
            else:
                st.error(f"### 🔴 Kredi Skoru: {pred_class} (Düşük / Riskli)")
                st.write("Gecikme sıklığı veya borç yükü yüksek risk sinyali üretiyor.")

            st.caption(
                f"**Kullanılan Model:** {selected_model_label} | "
                f"**Kredi Geçmişi:** {int(credit_history_total_months)} Ay | "
                f"**Borç/Gelir Oranı:** %{debt_to_income_ratio * 100:.2f}"
            )

        with res_col2:
            if probabilities is not None:
                st.subheader("📊 Sınıf Olasılık Dağılımı")
                prob_df = pd.DataFrame({
                    "Kredi Skoru Sınıfı": label_encoder.classes_,
                    "Olasılık (%)": np.round(probabilities * 100, 2)
                }).sort_values("Olasılık (%)", ascending=False)

                for _, row in prob_df.iterrows():
                    cls_name = row["Kredi Skoru Sınıfı"]
                    pct = float(row["Olasılık (%)"])
                    st.progress(min(max(pct / 100.0, 0.0), 1.0), text=f"{cls_name}: %{pct:.2f}")

    except Exception as err:
        st.error(f"Tahmin sırasında bir hata oluştu: {err}")
