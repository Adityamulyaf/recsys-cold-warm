# Cold-to-Warm Threshold: Implementasi Proyek Kapita Selekta

Implementasi skala kecil dari proposed method di paper
**"Recommendation Is a Dish Better Served Warm"** (Gusak, Sukhorukov, Frolov, RecSys 2025, [arXiv:2508.07856](https://arxiv.org/abs/2508.07856)).

Metode paper adalah **framework evaluasi** untuk mencari berapa interaksi yang dibutuhkan user atau item agar dianggap *warm*. Supaya framework ini menghasilkan rekomendasi, dipakai model dasar **ItemKNN** (dan **EASE^R**). Keduanya termasuk model yang dipakai di paper.

**Kelompok 6:** Firizqi Aditya Mulya (L0124016), Andre Saputra (L0124038), Nurman Aqil Wicaksono (L0124139)

- Demo web: <https://adityamulyaf.github.io/recsys-cold-warm/>
- Data: [MovieLens-1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip) (tidak disertakan di repo karena lisensinya)
- [Manual instalasi](docs/MANUAL_INSTALASI.md)
- [Catatan tambahan](docs/CATATAN_TAMBAHAN.md)

## Struktur
| File | Isi |
|---|---|
| `src/coldwarm.py` | split global timepoint, ItemKNN, EASE^R, HR/NDCG & HR\*/NDCG\*, analisis User-Based & Item-Based, deteksi threshold dengan sliding window |
| `notebooks/01_toy_example.ipynb` | contoh hitung manual (6 user × 6 item) dari input sampai threshold, untuk slide |
| `notebooks/02_ml1m_experiment.ipynb` | eksperimen MovieLens-1M; hasilnya dibandingkan dengan Table 2 paper |
| `results/` | grafik & CSV hasil notebook 02 |
| `web/` | demo web interaktif (React, statis); data diekspor oleh `scripts/export_demo_data.py`, lihat [web/README.md](web/README.md) |
| `prototype/` | prototipe Streamlit sebelumnya: `streamlit run prototype/app.py` |
| `app.py`, `src/demo_backend.py` | demo Streamlit (Andre): `streamlit run app.py` |
| `docs/` | paper, slide, deskripsi tugas, manual instalasi, dan catatan tambahan |

## Menjalankan
```bash
pip install -r requirements.txt
# unduh https://files.grouplens.org/datasets/movielens/ml-1m.zip, ekstrak ke data/raw/ml-1m/
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_toy_example.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_ml1m_experiment.ipynb
```
Bagian Item-Based di notebook 02 butuh ±30 menit (run terakhir 29.1 menit), ditambah ±30 menit untuk sanity check dan ablasi (set `RUN_ABLATION = False` untuk melewatinya). Set `RUN_ITEM_BASED = False` kalau hanya butuh User-Based.

## Kesesuaian dengan paper
| Komponen | Paper | Di sini |
|---|---|---|
| Split | Global timepoint kuantil 0.9; train/valid dibagi acak per user | sama |
| Tuning | 20 titik acak dari grid, di set validasi | 20 titik acak dari ruang Dacrema dkk. [9] (NDCG@10 validasi, 1.024 user validasi seperti [12]); ItemKNN untuk Item-Based di-tuning terpisah tanpa pruning |
| User-Based | model tetap; riwayat di-sample N secara uniform lalu diurutkan waktu; GT = interaksi pertama setelah GT; HR@10/NDCG@10; rata-rata atas user dengan ≥ N interaksi | sama; sampling diulang 5×; film di riwayat **lengkap** dibuang dari kandidat (**asumsi**, paper tidak merinci) |
| Item-Based | N interaksi acak item *i* + latih ulang; user test dikeluarkan dari train; item *i* dibuang dari test/valid; successive evaluation; HR\*/NDCG\* (Eq. 1–4); S = 1000 item; N sampai 64 | sama (S = 1000), ItemKNN tanpa pruning; latih ulang dihitung eksak lewat pembaruan satu kolom similarity (`ItemBasedItemKNN`); grid N **diperluas sampai 512** karena di N ≤ 64 semua metrik masih 0 |
| Threshold | sliding window least squares, slope positif tercuram | sama; **asumsi**: lebar window 3 titik, threshold = N terakhir di window itu (paper tidak menyebutkan keduanya) |
| Model | EASE^R, PureSVD, ItemKNN, SASRec-CE | ItemKNN, EASE^R |

Contoh di notebook 01 hanya ilustrasi perhitungan, bukan replikasi.

## Sitasi data
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19. DOI: [10.1145/2827872](https://doi.org/10.1145/2827872)
