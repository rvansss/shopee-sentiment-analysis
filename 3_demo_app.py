import pickle

# 1. Load "Otak" yang sudah jadi
print("Memuat model AI...")
with open('model_sentiment.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

print("\n=== DETEKSI SENTIMEN SHOPEE ===")
print("Ketik ulasan sesukamu (Ketik 'exit' untuk keluar)")

while True:
    # Input User
    kalimat = input("\n📝 Masukkan Ulasan: ")
    
    if kalimat.lower() == 'exit':
        break
        
    # Ubah kalimat jadi angka dulu (pakai vectorizer yang sama)
    kalimat_vec = vectorizer.transform([kalimat])
    
    # Prediksi
    hasil = model.predict(kalimat_vec)[0]
    probabilitas = model.predict_proba(kalimat_vec).max()
    
    # Tampilkan Hasil
    if hasil == 'POSITIF':
        print(f"😊 HORE! Ini ulasan POSITIF (Yakin: {probabilitas*100:.0f}%)")
    else:
        print(f"😡 WADUH! Ini ulasan NEGATIF (Yakin: {probabilitas*100:.0f}%)")