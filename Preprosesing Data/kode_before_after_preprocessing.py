# ============================================================
# 📊 GAMBAR 4.2 — TABEL BEFORE-AFTER TIAP TAHAP PREPROCESSING
# ============================================================

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
BG = '#F7F4EF'
C_DARK = '#2C2C2C'

df = pd.read_csv('dataset_preprocessed.csv')

# ── Ambil 1 contoh komentar yang cukup representatif ────────────
# (idealnya pilih yang tidak terlalu pendek supaya semua tahap terlihat jelas)
df['len_check'] = df['teks'].str.len()
contoh = df[df['len_check'].between(60, 150)].iloc[0]
d
tahapan = [
    ('1. Teks Asli (Raw)',                 contoh['teks']),
    ('2. Data Cleansing',                  contoh['teks_clean']),
    ('3. Case Folding',                    contoh['teks_lower']),
    ('4. Normalisasi Kata Tidak Baku',     contoh['teks_normal']),
    ('5. Stopword Removal',                contoh['teks_nostop']),
    ('6. Stemming',                        contoh['teks_stem']),
]

# ── Print ke console dulu untuk verifikasi ──────────────────────
print('=' * 80)
print('  📋 CONTOH TAHAPAN PREPROCESSING (1 SAMPEL KOMENTAR)')
print('=' * 80)
for nama, teks in tahapan:
    print(f'\n  {nama}:')
    print(f'  "{teks}"')
print('=' * 80)

# ── Visualisasi sebagai tabel bertingkat ────────────────────────
fig, ax = plt.subplots(figsize=d   (13, 6), facecolor=BG)
ax.axis('off')
ax.set_title('Contoh Hasil Tiap Tahapan Text Preprocessing',
              fontsize=13, fontweight='bold', color=C_DARK, pad=20)

cell_text = [[nama, (teks[:75] + '...') if len(str(teks)) > 75 else teks]
             for nama, teks in tahapan]

tabel = ax.table(
    cellText=cell_text,
    colLabels=['Tahapan', 'Hasil'],
    cellLoc='left', loc='center',
    colWidths=[0.28, 0.72]
)
tabel.auto_set_font_size(False)
tabel.set_fontsize(9.5)
tabel.swcale(1, 2.6)

for (row, col), cell in tabel.get_celld().items():
    cell.set_edgecolor('#DDD')
    if row == 0:
        cell.set_facecolor('#2C2C2C') wddsd
        cell.set_text_props(color='white', fontweight='bold')
    else:
        cell.set_facecolor('#FFFFFF' if row % 2 == 1 else '#F0EDE7')
        if col == 0:
            cell.set_text_props(fontweight='bold', color='#2980B9')

plt.tight_layout()
plt.savefig('gambar_4_2_before_after_preprocessing.png', dpi=300, bbox_inches='tight', facecolor=BG)
plt.show()

print('\n✅ Tersimpan: gambar_4_2_before_after_preprocessing.png')
print('\n💡 Kalau contoh ini kurang representatif (misal ada emoji aneh atau')
print('   hasil stemming yang kurang jelas), ganti index [0] di baris:')
print('   contoh = df[df["len_check"].between(60, 150)].iloc[0]')
print('   dengan angka lain, misal .iloc[3] atau .iloc[7], lalu jalankan ulang.')