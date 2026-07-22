# ============================================================
# 📊 GAMBAR 4.1 & TABEL 4.1 — DATA MENTAH & STATISTIK DESKRIPTIF
# ============================================================

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
BG = '#F7F4EF'
C_DARK = '#2C2C2C'
C_MID = '#555555'

# ── 1. Load kedua dataset ──────────────────────────────────────
df_mentah = pd.read_csv('dataset_komentar_youtube.csv')
df_prep   = pd.read_csv('dataset_preprocessed.csv')

# ── 2. GAMBAR 4.1: Tampilan contoh data mentah (sebagai tabel gambar) ──
contoh = df_mentah[['video_id', 'channel', 'teks']].head(6).copy()
contoh['teks'] = contoh['teks'].str.slice(0, 70) + '...'

fig, ax = plt.subplots(figsize=(13, 3), facecolor=BG)
ax.axis('off')
ax.set_title('Contoh Data Mentah Hasil Scraping — dataset_komentar_youtube.csv',
             fontsize=13, fontweight='bold', color=C_DARK, pad=20)

tabel = ax.table(
    cellText=contoh.values,
    colLabels=['Video ID', 'Channel', 'Teks Komentar (dipotong)'],
    cellLoc='left', loc='center',
    colWidths=[0.15, 0.2, 0.65]
)
tabel.auto_set_font_size(False)
tabel.set_fontsize(9)
tabel.scale(1, 2.2)

for (row, col), cell in tabel.get_celld().items():
    cell.set_edgecolor('#DDD')
    if row == 0:
        cell.set_facecolor('#2C2C2C')
        cell.set_text_props(color='white', fontweight='bold')
    else:
        cell.set_facecolor('#FFFFFF' if row % 2 == 0 else '#F7F4EF')

plt.tight_layout()
plt.savefig('gambar_4_1_data_mentah.png', dpi=300, bbox_inches='tight', facecolor=BG)
plt.show()
print('✅ Tersimpan: gambar_4_1_data_mentah.png\n')

# ── 3. TABEL 4.1: Statistik Deskriptif ──────────────────────────
n_mentah  = len(df_mentah)
n_prep    = len(df_prep)
n_dibuang = n_mentah - n_prep
pct_dibuang = n_dibuang / n_mentah * 100

stat_token = df_prep['jumlah_token'].describe()

print('=' * 65)
print('  📊 TABEL 4.1 — STATISTIK DESKRIPTIF DATA')
print('=' * 65)
print(f'  {"Keterangan":<40}{"Nilai":>20}')
print('  ' + '-' * 60)
print(f'  {"Jumlah data mentah (hasil scraping)":<40}{n_mentah:>20,}')
print(f'  {"Jumlah data setelah preprocessing":<40}{n_prep:>20,}')
print(f'  {"Data dibuang (duplikat/tidak valid)":<40}{n_dibuang:>20,}')
print(f'  {"Persentase data dibuang":<40}{pct_dibuang:>19.2f}%')
print('  ' + '-' * 60)
print(f'  {"Rata-rata jumlah token per komentar":<40}{stat_token["mean"]:>20.2f}')
print(f'  {"Median jumlah token":<40}{stat_token["50%"]:>20.1f}')
print(f'  {"Token minimum":<40}{stat_token["min"]:>20.0f}')
print(f'  {"Token maksimum":<40}{stat_token["max"]:>20.0f}')
print('=' * 65)

# ── 4. GAMBAR 4.3 (opsional): Histogram distribusi panjang komentar ──
fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
ax.set_facecolor('#FFFFFF')
for sp in ax.spines.values():
    sp.set_visible(False)

ax.hist(df_prep['jumlah_token'], bins=30, color='#2980B9', edgecolor='white', alpha=0.85)
ax.axvline(stat_token['mean'], color='#C0392B', linestyle='--', linewidth=2,
           label=f'Rata-rata: {stat_token["mean"]:.1f} token')
ax.set_title('Distribusi Jumlah Token per Komentar\nIsu Ijazah Joko Widodo',
              fontsize=13, fontweight='bold', color=C_DARK, pad=15)
ax.set_xlabel('Jumlah Token', fontsize=10, color=C_MID)
ax.set_ylabel('Frekuensi', fontsize=10, color=C_MID)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
plt.savefig('gambar_4_3_histogram_token.png', dpi=300, bbox_inches='tight', facecolor=BG)
plt.show()
print('\n✅ Tersimpan: gambar_4_3_histogram_token.png')