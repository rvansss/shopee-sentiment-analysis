import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import pickle

# 1. Load Data
print("⏳ Loading data...")
df = pd.read_csv('shopeebersih.csv')

# Data X (Teks Ulasan) dan y (Label: POSITIF/NEGATIF)
X = df['Review']
y = df['SENTIMEN']

# 2. Vectorization (Ubah Kata Jadi Angka)
# TF-IDF akan mengubah kalimat jadi tabel angka raksasa
print("🔠 Mengubah teks menjadi angka (Vectorization)...")
vectorizer = TfidfVectorizer(max_features=5000) # Ambil 5000 kata terpenting aja
X_vec = vectorizer.fit_transform(X)

# 3. Split Data (80% Belajar, 20% Ujian)
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# 4. Training Model (Naive Bayes)
print("🤖 Sedang melatih AI membaca bahasa manusia...")
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Evaluasi
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Selesai! Akurasi Model: {acc*100:.2f}%")
print(classification_report(y_test, y_pred))

# 6. Simpan Model & Vectorizer (Biar bisa dipakai di app lain)
# Kita butuh dua-duanya: Kamus Bahasa (Vectorizer) dan Otaknya (Model)
with open('model_sentiment.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("💾 Model disimpan ke 'model_sentiment.pkl' & 'vectorizer.pkl'")