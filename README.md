# 💳 Credit Score Classification — Machine Learning & Deep Learning Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-credit-score-classification.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Credit_Score_Classification_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)](https://www.tensorflow.org/)

Bireylerin gelir, borçlanma, kredi kartı kullanımı, gecikmiş ödeme geçmişi ve finansal davranış göstergelerini inceleyerek kredi skoru dilimini (**Poor**, **Standard**, **Good**) tahmin eden çok sınıflı (multi-class) Makine Öğrenmesi ve Derin Öğrenme (ANN) projesi.

🔗 **Canlı Uygulama (Streamlit):** [https://anil-credit-score-classification.streamlit.app/](https://anil-credit-score-classification.streamlit.app/)  
📦 **Model Ağırlıkları (Hugging Face Hub):** [Anl08By/Credit_Score_Classification_Project](https://huggingface.co/Anl08By/Credit_Score_Classification_Project)

---

## 📌 Proje Özeti ve İş Akışı

1. **Veri Temizliği ve Aykırı Değer Yönetimi:** Finansal metriklerdeki bozuk karakterler ve veri tipi uyumsuzlukları giderilmiş, genelleme yeteneğini düşüren kimlik/tanımlayıcı sütunlar çıkarılmış ve `Annual_Income` gibi çarpık dağılımlı sayısal değişkenlerde `IQR` tabanlı aykırı değer kontrolü/baskılaması uygulanmıştır.
2. **Özellik Mühendisliği ve Kodlama:** Müşterinin borç yükünü, ödeme disiplini göstergelerini ve kredi geçmişini temsil eden öznitelikler düzenlenmiş; hedef değişken `LabelEncoder`, kategorik bağımsız değişkenler ise `One-Hot Encoding` ile sayısallaştırılmıştır.
3. **Ölçeklendirme ve Sınıf Dengeleme (`SMOTE`):** Eğitim ve test ayrımı sonrasında özellikler `StandardScaler` ile ölçeklendirilmiş; kredi skoru sınıfları arasındaki dağılım dengesizliğini gidermek üzere yalnızca eğitim verisine **`SMOTE`** uygulanmıştır.
4. **Çoklu Model Karşılaştırması ve Canlı Dağıtım:** 10 geleneksel sınıflandırma algoritması ve `EarlyStopping` destekli Yapay Sinir Ağı (ANN) modeli eğitilmiş; kaydedilen model ve ön işleme nesneleri (`scaler.pkl`, `label_encoder.pkl`, `features.pkl`) Hugging Face Hub üzerinden Streamlit uygulamasına bağlanmıştır.

---

## 📊 Öne Çıkan Model Performansları (Test Seti)

| Model                           | Test Accuracy | Değerlendirme Notu                                          |
| :------------------------------ | :-----------: | :---------------------------------------------------------- |
| **RandomForestClassifier**      |  **%78.74**   | En yüksek doğruluk ve sınıf ayrım başarısı (Önerilen Model) |
| **CatBoostClassifier**          |    %75.09     | Güçlü gradyan artırma performansı                           |
| **XGBClassifier**               |    %74.60     | Yüksek genelleme başarısı                                   |
| **ANN (Deep Learning - Keras)** |    %66.76     | Çok sınıflı Softmax çıkışlı sinir ağı (`Test Loss: ~0.72`)  |

_(Not: Uygulama yan menüsünden eğitilen 10 geleneksel ML modelinin tamamı ve ANN modeli seçilerek anlık tahmin karşılaştırması yapılabilmektedir.)_

---

## 📂 Proje Dizin Yapısı

```text
├── Credit_Score_Classification_Project_Solution.ipynb  # EDA, Veri Temizleme, SMOTE, ML & ANN Eğitimi
├── app.py                                              # Streamlit Web Uygulaması (HF Hub Entegreli)
├── requirements.txt                                    # Gerekli Python Kütüphaneleri
├── .gitignore                                          # Git Hariç Tutma Kuralları
└── README.md                                           # Proje Dokümantasyonu
```

---

## 🚀 Yerel Kurulum ve Çalıştırma

```bash
# Depoyu klonlayın
git clone [https://github.com/ANIL08BY/Credit_Score_Classification_Project.git](https://github.com/ANIL08BY/Credit_Score_Classification_Project.git)
cd Credit_Score_Classification_Project

# Bağımlılıkları yükleyin
pip install -r requirements.txt

# Streamlit uygulamasını başlatın (Modeller Hugging Face Hub'dan otomatik indirilir)
streamlit run app.py
```

---

## 👤 Geliştirici

**Anıl Bilgehan Yüzgeç**

- GitHub: [@ANIL08BY](https://github.com/ANIL08BY)
- Hugging Face: [@Anl08By](https://huggingface.co/Anl08By)
