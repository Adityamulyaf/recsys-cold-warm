# Demo web Cold-to-Warm

Katalog film ala layanan streaming. Klik poster untuk menandai film sudah ditonton. Baris
Untukmu langsung berisi rekomendasi ItemKNN sejak film pertama. Statusnya cold selama riwayat
kurang dari 4 film (threshold hasil eksperimen) dan warm setelahnya. Indikator di kanan atas
menunjukkan seberapa matang rekomendasinya, dihitung dari kurva HR@10 eksperimen. Baris
Populer sekarang tetap ada sebagai pembanding.

Di bawah Untukmu ada daftar berapa film yang berganti setiap kali satu film ditambahkan,
dibanding rata-rata user test (sekitar 7 dari 12 di 1 → 2 film, sekitar 1 di 20 film).
Poster yang baru masuk diberi label "Baru masuk".

"Coba user asli" memutar ulang riwayat 6 user test (3 berakhir HIT, 3 berakhir Miss). Film
ditambahkan satu per satu, dan di setiap N terlihat peringkat film pertama yang user itu tonton
setelah tanggal batas. HIT berarti masuk 10 besar, sama seperti HR@10 di eksperimen.

Baris "Baru ditambahkan" menunjukkan sisi Item-Based: 16 film yang dipura-purakan baru.
Klik salah satunya untuk menggeser jumlah penonton (1 sampai 512) dan melihat seberapa
sering film itu masuk Top-10/Top-100 user test, serta film apa yang dianggap mirip. Labelnya
tetap Cold: threshold Item-Based di eksperimen ini >= 512 (kurva masih naik di N terbesar).
Film-film ini tidak ikut direkomendasikan di baris lain.
Rekomendasi dihitung langsung di browser dari matriks kemiripan ItemKNN yang diekspor
oleh Python, jadi hasilnya sama persis dengan `src/coldwarm.py` (dicek oleh `npm test`).

## Menjalankan

```bash
cd web
npm install
npm run dev        # buka http://localhost:5173
```

Untuk presentasi tanpa internet: `npm run build` lalu `npx vite preview`. Semua data ada di
`public/data/`, tidak ada panggilan ke layanan luar.

## Memperbarui data

Data di `public/data/` dibuat oleh `scripts/export_demo_data.py` (sekitar 15 detik, butuh
`data/raw/ml-1m/`). Jalankan ulang kalau parameter model atau isi `results/` berubah:

```bash
python scripts/export_demo_data.py   # dari root repo
cd web && npm test                   # Top-10 browser harus identik dengan Python
```

| File | Isi |
|---|---|
| `knn.bin` | baris matriks similarity ItemKNN (k=406, shrink=28), format CSR biner |
| `movies.json` | judul, tahun, genre, popularitas 3.706 film |
| `user_curve.json` | HR@10 vs N untuk ItemKNN dan fallback populer (angka di penjelasan "Kenapa 4 film?") |
| `meta.json` | info dataset dan threshold |

## Deploy

`.github/workflows/pages.yml` menjalankan tes, build, lalu deploy ke GitHub Pages setiap
ada perubahan `web/` di `main`. Aktifkan sekali di Settings → Pages → Source: GitHub Actions.

## Struktur kode

- `src/lib/recommender.ts`: skor ItemKNN, Top-K, fallback populer
- `src/lib/useRecs.ts`: baris rekomendasi, status cold/warm, dan kematangan (`maturityAt`)
- `src/components/`: header (pencarian, indikator cold/warm), baris film, poster
- `tests/recommender.test.ts`: paritas dengan Python memakai `tests/fixtures/parity.json`
