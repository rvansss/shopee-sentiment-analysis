import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# 1. Load Data
print("📖 Membaca data ulasan Shopee...")
df = pd.read_csv('shopeebersih.csv')

# Cek kolom (biasanya 'Review' dan 'SENTIMEN')
print(f"Total Data: {len(df)}")
print(df.head())

# 2. Pisahkan Data Positif & Negatif
text_positif = " ".join(df[df['SENTIMEN'] == 'POSITIF']['Review'])
text_negatif = " ".join(df[df['SENTIMEN'] == 'NEGATIF']['Review'])

# 3. Buat WordCloud (Awan Kata)
print("\n🎨 Sedang menggambar WordCloud...")

# Setup WordCloud
wc = WordCloud(width=800, height=400, background_color='white', colormap='Greens')
wc_neg = WordCloud(width=800, height=400, background_color='black', colormap='Reds')

# Generate Gambar
img_pos = wc.generate(text_positif)
img_neg = wc_neg.generate(text_negatif)

# Tampilkan Plot
plt.figure(figsize=(14, 7))

# Plot Positif
plt.subplot(1, 2, 1)
plt.imshow(img_pos, interpolation='bilinear')
plt.title('Kata-kata Ulasan POSITIF 😊')
plt.axis('off')

# Plot Negatif
plt.subplot(1, 2, 2)
plt.imshow(img_neg, interpolation='bilinear')
plt.title('Kata-kata Ulasan NEGATIF 😡')
plt.axis('off')

plt.tight_layout()
plt.savefig('wordcloud_sentiment.png')
print("✅ Gambar tersimpan: wordcloud_sentiment.png")