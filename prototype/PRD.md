# PRD — Cold-to-Warm Simulator (Prototipe Interaktif)

- **Nama Produk:** Cold-to-Warm Simulator
- **Versi:** 1.0 (Prototipe Demo Kapita Selekta Ilmu Komputer — Kelompok 6)
- **Bahasa UI:** Bahasa Indonesia
- **Target Platform:** Aplikasi Web Lokal berbasis Streamlit (`streamlit run prototype/app.py`), sekaligus kompatibel untuk deploy ke Streamlit Community Cloud.
- **Referensi Ilmiah:** *"Recommendation Is a Dish Better Served Warm"* (Gusak, Sukhorukov, Frolov, RecSys 2025) & hasil eksperimen repositori `recsys-cold-warm`.
- **Dokumen Desain:** [DESIGN.md](DESIGN.md)

---

## 1. Latar Belakang & Tujuan

Eksperimen di `notebooks/02_ml1m_experiment.ipynb` membuktikan bahwa:
1. Pada sisi **User-Based** di MovieLens-1M, performa rekomendasi melonjak tajam di awal lalu mendatar setelah **N = 4** interaksi (ItemKNN) dan **N = 3** interaksi (EASE^R).
2. Pada sisi **Item-Based**, ItemKNN cosine hasil tuning (`shrink=427, alpha=0.5`) sangat bias ke film populer sehingga film baru mulai muncul di `N = 128–192` dan belum datar di `N = 512`, sedangkan mengubah `shrink` dan `alpha` (*asymmetric cosine*) mengubah drastis perilaku tersebut.

**Tujuan Prototipe:**
Membungkus modul yang sudah ada (`src/coldwarm.py`) dan hasil eksperimen (`results/*.csv`) menjadi aplikasi web interaktif 2 tab agar dosen dan audiens dapat **merasakan langsung kegunaan praktis threshold *cold-to-warm*** — kapan sistem harus memakai *fallback* populer dan kapan mulai melakukan personalisasi, serta bagaimana nasib sebuah film baru di data latih.

---

## 2. Target Pengguna & Skenario Demo

- **Presenter (Kelompok 6):** Mendemokan transisi *cold → warm* dalam 3–5 menit saat presentasi tanpa menjalankan ulang notebook yang lambat.
- **Dosen / Penguji:** Mencoba langsung memilih film favorit sendiri, mengganti model (`ItemKNN` vs `EASE^R`), menggeser threshold (*what-if*), dan memverifikasi temuan ablasi Item-Based.

---

## 3. Ruang Lingkup Fitur

### 3.1 Sidebar Global (Pengaturan Simulator)
| Kontrol | Tipe | Default | Perilaku |
|---|---|---|---|
| **Model Rekomendasi** | Radio / Selectbox | `ItemKNN (k=406, shrink=28)` | Pilihan: `ItemKNN` atau `EASE^R (λ=909.5)`. Mengubah model otomatis menyesuaikan default threshold user. |
| **Threshold User ($N_{\text{warm}}$)** | Slider (`1`–`15`) | `4` (ItemKNN) / `3` (EASE^R) | Menentukan batas kapan sistem beralih dari *fallback* populer ke rekomendasi personal. Bisa digeser manual untuk skenario *what-if*. |
| **Jumlah Rekomendasi ($K$)** | Slider (`5`–`20`) | `10` | Jumlah kartu film yang ditampilkan di daftar rekomendasi Tab 1. |
| **TMDB API Key (Opsional)** | Env var `TMDB_API_KEY` / input opsional | Kosong (fallback) | Jika diisi, aplikasi otomatis memuat poster/backdrop asli dari TMDB API untuk film yang tampil di Top-K & Tab 2; jika kosong/offline, otomatis memakai tampilan *Cinema Slate* tanpa error. |
| **Info Dataset & Eksperimen** | Ringkasan statis | — | Menampilkan fakta nyata dari split GT 0.9: `6.040 user`, `3.706 film`, `1.180 user test`, `1.024 user validasi`. |

---

### 3.2 Tab 1: Simulasi User Baru (Sisi User-Based)

**Pertanyaan yang dijawab layar ini:** *"Mulai tontonan ke berapa rekomendasi personal layak menggantikan daftar film populer?"*

1. **Panel Input Riwayat User:**
   - **Pencarian Film:** Dropdown/multiselect pencarian berdasarkan judul & genre dari `movies.dat` (hanya film yang ada di katalog training ML-1M).
   - **Preset Skenario Cepat (3 tombol):**
     - `Pecinta Sci-Fi` (mis. *Star Wars: Episode IV*, *The Matrix*, *Terminator 2*, *Blade Runner*)
     - `Komedi 90-an` (mis. *Groundhog Day*, *Toy Story*, *Wayne's World*, *Austin Powers*)
     - `Drama Klasik` (mis. *The Shawshank Redemption*, *Forrest Gump*, *Schindler's List*, *One Flew Over the Cuckoo's Nest*)
     - Klik preset menambahkan film secara bertahap atau langsung mengisi riwayat (disediakan tombol `Tambah 1 Film Acak` & `Reset Riwayat`).
   - **Daftar Riwayat Saat Ini:** Ditampilkan sebagai chip film yang bisa dihapus satu per satu.

2. **Indikator Kehangatan (*Warmth Meter*):**
   - Menampilkan progress bar dari `0` sampai `threshold` dengan label angka tabular (`N / threshold interaksi`).
   - **Jika $N < \text{threshold}$:** Status **`COLD · MODE FALLBACK`** (biru `#5799EF`). Pesan menjelaskan bahwa data user belum cukup sehingga sistem menyajikan film terpopuler yang belum ditonton.
   - **Jika $N \ge \text{threshold}$:** Status **`WARM · PERSONALISASI AKTIF`** (emas `#F5C518`). Pesan menjelaskan bahwa sistem otomatis beralih ke rekomendasi personal dari model aktif (`ItemKNN` atau `EASE^R`).

3. **Grid Rekomendasi Top-K Real-Time:**
   - Setiap kali user menambah/menghapus 1 film, daftar Top-K langsung diperbarui (< 200 ms).
   - Film yang sudah ada di riwayat **selalu difilter keluar** (`filter_seen=True`).
   - Setiap kartu menampilkan: Peringkat `#1..#K`, Judul, Tahun Rilis, Genre, Metrik (jumlah penonton saat Fallback / skor model saat Personal), dan tombol `+ Tambah ke Riwayat`.
   - **Penjelasan Rekomendasi (Explainability):** Saat mode Personal dengan `ItemKNN`, tiap kartu menampilkan maks. 2 film dari riwayat user yang memberi kontribusi kemiripan terbesar (*"Mirip dengan: ..."*).
   - **Toggle Perbandingan (*"Bandingkan Personal vs Fallback saat Cold"*):** Saat $N > 0$ dan masih Cold, user dapat mengaktifkan toggle untuk melihat 2 kolom berdampingan: kiri = Fallback Populer (aktif), kanan = Pratinjau Personal (masih dingin) agar terlihat perbedaannya.

4. **Grafik Konteks Eksperimen (User-Based):**
   - Menampilkan kurva `HR@10` terhadap `N` dari hasil eksperimen ML-1M (model aktif) dengan judul pertanyaan: *"Pada N berapa akurasi HR@10 mulai mendatar?"*
   - Menampilkan garis vertikal putus-putus pada nilai threshold eksperimen dan **titik sorot pada nilai `N` user saat ini**.

---

### 3.3 Tab 2: Simulasi Film Baru (Sisi Item-Based)

**Pertanyaan yang dijawab layar ini:** *"Butuh berapa penonton di data latih sampai sebuah film baru mulai muncul di rekomendasi, dan bagaimana pengaruh rumus kemiripan?"*

1. **Panel Kontrol Film & Parameter:**
   - **Pilih Film Uji:** Dropdown film dari katalog ML-1M yang memiliki $\ge 200$ interaksi di data latih (urut popularitas, disertai info jumlah interaksi aslinya di train).
   - **Slider Jumlah Interaksi Latih ($N$):** Pilihan nilai diskrit mengikuti grid eksperimen (`1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 384, 512`, otomatis dibatasi maks. sesuai jumlah interaksi asli film tersebut di train).
   - **Preset Ablasi Rumus Kemiripan (Radio):**
     1. `Cosine — Hasil Tuning (shrink = 427, α = 0.5)` *(default)*
     2. `Cosine — Tanpa Shrink (shrink = 0, α = 0.5)`
     3. `Asymmetric Cosine (shrink = 0, α = 1.0)`

2. **Hasil Simulasi Real-Time untuk 1 Film:**
   - Menggunakan perhitungan cepat kolom kemiripan berbasis `ItemBasedItemKNN` pada sampel `200` user test tetap (seed deterministik) agar simulasi berjalan **< 1 detik** setiap kali slider digeser (bukan 15 menit).
   - Menampilkan 3 metrik nyata:
     - **Status Keterlihatan:** `TERSEMBUNYI (COLD)` jika `HR*@100 == 0`, atau `MULAI MUNCUL` jika `HR*@100 > 0`.
     - **HR\*@100** & **HR\*@10** (persentase user test yang mendapatkan film ini di Top-100 / Top-10).
     - **Peringkat Terbaik** yang dicapai film tersebut di antara user test (atau `> 100` jika belum muncul).
   - Menampilkan **Daftar Contoh User Test** (maks. 5 user teratas) yang berhasil menerima rekomendasi film tersebut, lengkap dengan peringkatnya dan 3 film contoh dari riwayat user test tersebut. Jika `HR*@100 == 0`, tampilkan *empty state* yang informatif sesuai `DESIGN.md`.

3. **Grafik Perbandingan Ablasi (Dari Data Eksperimen Penuh):**
   - Memuat langsung `results/item_based_ablation.csv` dan `results/item_based_itemknn_raw.csv` (atau menampilkan tabel + kurva ringkasan ablasi) dengan judul: *"Bagaimana pengaruh shrink dan alpha terhadap kemunculan film di ML-1M?"*
   - Menyorot temuan utama: sampai `N = 64` semua varian cosine mendekati `0`, sementara `asymmetric α = 1.0` membalik arah kurva.

---

## 4. Kebutuhan Non-Fungsional & Teknis

1. **Integrasi Kode Eksisting (DRY):**
   - Wajib mengimpor dan memakai langsung `load_ml1m`, `encode`, `global_timepoint_split`, `to_matrix`, `ItemKNN`, `EASE`, `recommend` dari `src/coldwarm.py` tanpa menyalin ulang rumus model.
   - Tidak mengubah logika atau hasil eksperimen pada `src/coldwarm.py` maupun notebook yang sudah ada.
2. **Akses Data Otomatis (Offline-First + Poster TMDB Opsional):**
   - Membaca `ratings.dat` dan `movies.dat` dari `data/raw/ml-1m/` jika sudah diekstrak, atau **langsung dari dalam `data/raw/ml-1m.zip`** menggunakan `zipfile` Python jika belum diekstrak.
   - Semua file CSV hasil eksperimen dibaca dari `results/` jika tersedia, dengan penanganan aman jika file opsional belum ada.
   - **Poster TMDB:** Diambil secara *on-demand* lewat `https://api.themoviedb.org/3/search/movie` (pakai judul bersih + tahun rilis, timeout singkat `3 detik`, di-cache di memori & opsional file lokal agar tidak memanggil API berulang). Jika key kosong, timeout, atau offline, langsung fallback ke *Cinema Slate* tanpa mengganggu interaksi.
3. **Performa & Caching:**
   - Startup awal (load data + split GT 0.9 + fit ItemKNN & EASE^R): maks. **5–8 detik** (menggunakan `@st.cache_resource`).
   - Interaksi di Tab 1 (tambah/hapus film, ganti model, geser threshold): **< 200 ms**.
   - Interaksi di Tab 2 (geser slider $N$, ganti film, ganti preset ablasi): **< 1 detik**.
4. **Isolasi Folder Prototype:**
   - Semua file khusus prototipe (`DESIGN.md`, `PRD.md`, `PLAN.md`, `requirements.txt`, `app.py`, `simulator.py`, `styles.py`, `tests/`) berada di dalam folder `prototype/` agar repositori eksperimen tetap bersih.
5. **Kualitas & Pengujian:**
   - Seluruh logika non-UI (`simulator.py`: parsing judul+tahun, fallback populer, transisi cold→warm, filter_seen, explainability ItemKNN, simulasi 1-item Item-Based) wajib memiliki unit test di `prototype/tests/test_simulator.py` dan lulus `pytest`.

---

## 5. Kriteria Penerimaan (Acceptance Criteria)

- [ ] Menjalankan `streamlit run prototype/app.py` dari root `recsys-cold-warm/` membuka aplikasi tanpa error meski `ml-1m.zip` belum diekstrak.
- [ ] Di Tab 1, saat `N = 0..3` (ItemKNN) status menunjukkan `COLD · MODE FALLBACK` dengan daftar film populer; begitu film ke-4 ditambahkan, status otomatis berubah menjadi `WARM · PERSONALISASI AKTIF` dengan rekomendasi personal dan alasan kemiripan.
- [ ] Film yang sudah dipilih user tidak pernah muncul lagi di daftar Top-K rekomendasi (baik mode Fallback maupun Personal).
- [ ] Mengganti model ke `EASE^R` mengubah default threshold ke `3` dan memperbarui rekomendasi.
- [ ] Di Tab 2, menggeser slider `N` dari `1` ke `512` dan mengganti preset `shrink`/`alpha` memperbarui metrik `HR*@100`, `HR*@10`, peringkat terbaik, dan daftar user test dalam < 1 detik.
- [ ] Seluruh tampilan mematuhi `prototype/DESIGN.md` (tema gelap IMDb/7Movies, aksen `#F5C518` terkendali, tanpa emoji dekoratif, tanpa angka fiktif, tanpa tombol mati).
- [ ] Semua unit test di `prototype/tests/test_simulator.py` lulus 100%.
