# DESIGN.md — Cold-to-Warm Simulator

Dokumen sistem desain UI/UX untuk prototipe **Cold-to-Warm Simulator** (Streamlit, Bahasa Indonesia). Desain ini mengadaptasi karakter visual bioskop/katalog film dari **IMDb** dan **7Movies** dengan disiplin ketat **Anti-Slop UI** (tanpa dekorasi kosong, tanpa emoji hiasan, tanpa angka rekaan, dan tanpa kontrol mati).

---

## 1. Identitas Visual & Adaptasi Referensi

| Elemen | Diadaptasi dari | Cara Penerapan di Cold-to-Warm Simulator |
|---|---|---|
| **Kanvas Gelap Sinematik** | 7Movies (`#0A0A0A`) + IMDb (`#121212` / `#1A1A1A`) | Tema gelap beralasan kuat (R-21): aplikasi eksplorasi katalog film & simulator rekomendasi. Latar utama `#0A0A0A`, permukaan kartu solid `#141414`, kontrol sekunder `#1F1F1F`. |
| **Aksen Emas Bioskop** | IMDb Gold (`#F5C518`) | Dipakai secara terkendali (1 aksen utama) untuk momen kunci: status **WARM (Personal)**, tombol aksi utama, bintang/skor rekomendasi, dan penanda garis vertikal `4px` pada judul bagian aktif. |
| **Penanda Status Dingin** | IMDb Action Blue (`#5799EF`) | Dipakai khusus untuk status **COLD (Fallback Populer)** dan tautan/filter interaktif agar perbedaan fase *cold* vs *warm* langsung terbaca tanpa perlu teks panjang. |
| **Dock Navigasi Mengambang** | 7Movies floating pill dock | Satu-satunya elemen yang memakai *glassmorphism* (`rgba(20,20,20,0.78)` + `backdrop-filter: blur(10px)` + border `1px solid rgba(255,255,255,0.12)`), mematuhi batas dosis R-10 (maks. 1–2 elemen). |
| **Kartu Film Terstruktur** | IMDb dark card footer + 7Movies clean metadata | Kartu solid `#141414` dengan header sinematik berasio konsisten (`16:9` kompak untuk rail/grid 3–5 kolom), tahun rilis & genre dalam tipografi tabular, tombol aksi tunggal (`+ Tonton` / `✓ Ditonton`), dan alasan rekomendasi yang nyata dari data. |
| **Tombol "Pilihkan untuk Saya"** | 7Movies `/discover` ("Pick one for me") | Diadaptasi menjadi tombol **Preset Skenario Cepat** (mis. *Pecinta Sci-Fi*, *Komedi 90-an*, *Drama Klasik*) agar demo di depan dosen instan tanpa mengetik lama. |

**Yang Sengaja TIDAK Diambil (Anti-Slop R-24, R-26):**
- Tidak ada tombol `Sign in`, `IMDbPro`, `Trailer`, `Discord`, atau `Ads` karena tidak punya fungsi nyata di simulator.
- Tidak ada poster stok/rekaan. Poster asli diambil secara *on-demand* dari **TMDB API** (`w500` backdrop/poster) hanya untuk film yang tampil di layar (Top-K & film uji), dengan **fallback otomatis** ke *cinema slate* deterministik berbasis tahun & genre jika `TMDB_API_KEY` tidak diisi atau koneksi offline. Setiap media wajib memiliki `aspect-ratio` tetap agar tidak pernah terjadi *layout shift* (R-40).

---

## 2. Token Warna (Palet Terkendali — R-01, R-29)

Maksimal 2 permukaan netral + 1 aksen utama + 1 warna status fungsional:

| Token | Hex | Penggunaan |
|---|---|---|
| `--bg-canvas` | `#0A0A0A` | Latar belakang utama halaman |
| `--bg-surface` | `#141414` | Kartu film, panel metrik, kontainer grafik (solid, tanpa blur) |
| `--bg-elevated` | `#1F1F1F` | Input pencarian, tombol sekunder, dropdown, chip tidak aktif |
| `--border-subtle` | `#262626` | Garis tepi `1px` untuk pemisah kartu & panel |
| `--text-primary` | `#FFFFFF` | Judul halaman, judul film, angka metrik utama |
| `--text-secondary` | `#A3A3A3` | Tahun rilis, genre, label sumbu, penjelasan pendek |
| `--accent-warm` | `#F5C518` | **Status WARM**, tombol CTA utama, penanda peringkat `#1–#3`, garis batas threshold pada grafik |
| `--state-cold` | `#5799EF` | **Status COLD**, mode fallback populer, tombol tambah ke riwayat |
| `--state-success` | `#22C55E` | Hanya untuk status terkonfirmasi (`✓ Ditonton` / film berhasil masuk Top-K) |

**Aturan Larangan Warna:**
- Dilarang memakai gradien biru-ungu, neon, atau *glow* di sekitar kartu/badge (R-01, R-13).
- Warna `--accent-warm` (`#F5C518`) tidak boleh dipasang di semua tombol sekaligus; hanya muncul pada momen perubahan status ke **WARM** dan elemen fokus utama.

---

## 3. Tipografi (R-06)

Diadaptasi dari `7Movies` (`Manrope` + `DM Mono`), dimuat lewat Google Fonts CSS di Streamlit dengan fallback sistem sans-serif/monospace:

- **UI & Judul (`Manrope`):**
  - Judul Aplikasi (H1): `28px`, weight `700`, letter-spacing `-0.02em`, `#FFFFFF`. Tanpa *eyebrow pill badge* di atas H1 (R-09).
  - Judul Bagian (H2): `18px`, weight `700`, `#FFFFFF`, dengan garis vertikal kiri `4px` hanya jika menandai status aktif (`#F5C518` saat Warm, `#5799EF` saat Cold — R-31).
  - Judul Kartu Film: `14px`, weight `600`, maks. 2 baris (`line-clamp: 2`).
  - Teks Pendukung / Penjelasan: `13px`, weight `400`, `#A3A3A3`, `line-height: 1.5`.
- **Angka & Data (`DM Mono`, `font-variant-numeric: tabular-nums`):**
  - Dipakai **khusus** untuk angka terukur: rasio kehangatan (`2 / 4`), skor kemiripan (`1.685`), tahun rilis (`1994`), `HR@10`, `HR*@100`, dan nilai `N`. Tidak pernah dipakai sebagai judul besar dekoratif.

---

## 4. Spasi, Radius & Elevasi (R-05, R-11, R-12)

- **Radius:**
  - `6px` — Kartu film, input teks, tombol standar.
  - `8px` — Panel metrik, kontainer grafik, banner status kehangatan.
  - `999px` — Hanya untuk dock tab utama dan chip genre/riwayat yang bisa dihapus (`×`).
- **Elevasi & Bayangan:**
  - Kartu dan panel duduk **datar** (`box-shadow: none`, batas `1px solid #262626`).
  - Bayangan halus (`0 8px 24px rgba(0,0,0,0.45)`) hanya dipakai pada dock navigasi atas agar terpisah dari konten di bawahnya (R-12).
- **Ritme Tata Letak (R-05):**
  - **Bukan** template dashboard standar (4 stat card identik + chart + tabel).
  - Setiap layar dibangun di sekitar **satu keputusan utama**:
    - **Tab 1 (User Baru):** Kiri/atas fokus pada kontrol riwayat + *Warmth Meter* besar yang langsung berubah wujud saat melewati threshold; bagian utama adalah **grid katalog rekomendasi Top-K**; bagian bawah adalah **grafik kurva HR@10 eksperimen** dengan titik posisi `N` user saat ini.
    - **Tab 2 (Film Baru):** Atas adalah pemilih film + **Slider `N`** + pemilih preset ablasi (`shrink`/`alpha`); tengah adalah **indikator status keterlihatan film** (HR\*@100, HR\*@10, peringkat terbaik) berdampingan dengan **grafik perbandingan ablasi**; bawah adalah daftar contoh user test yang menerima rekomendasi film tersebut.

---

## 5. Komponen Kunci & State (R-04, R-27)

### 5.1 Tanpa Emoji Dekoratif (R-04)
Seluruh teks UI, judul, badge, dan tombol **bebas emoji** (tidak ada `❄️`, `🔥`, `🚀`, `✅`). Status dinyatakan lewat tipografi + warna fungsional:
- Badge Cold: `COLD · MODE FALLBACK` (latar `rgba(87,153,239,0.14)`, teks `#5799EF`, border `1px solid rgba(87,153,239,0.35)`).
- Badge Warm: `WARM · PERSONALISASI AKTIF` (latar `rgba(245,197,24,0.14)`, teks `#F5C518`, border `1px solid rgba(245,197,24,0.4)`).

### 5.2 Kartu Film Rekomendasi (Adaptasi IMDb + 7Movies)
Setiap kartu menampilkan hanya data nyata dari MovieLens-1M, TMDB (opsional), dan model:
1. **Header Kartu (`16:9` dengan `aspect-ratio: 16/9`, `object-fit: cover`):**
   - **Jika `TMDB_API_KEY` aktif & poster ditemukan:** Menampilkan foto backdrop/poster asli film dari TMDB dengan overlay tipis di pojok atas untuk nomor peringkat (`#1`, `#2`, ... dalam `DM Mono`) dan tahun rilis (`1994`), mirip kartu widescreen 7Movies.
   - **Fallback otomatis (offline / tanpa key / tidak ditemukan):** *Cinema slate* solid gelap `#1A1A1A` dengan aksen genre halus, nomor peringkat, tahun rilis, dan tag genre utama.
2. **Judul Film:** Judul bersih tanpa tahun ganda (karena tahun sudah dipisah ke header).
3. **Baris Metrik Nyata:**
   - Pada mode **Fallback (Cold):** Jumlah penonton di data latih (mis. `1.970 penonton`).
   - Pada mode **Personal (Warm):** Skor model (mis. `Skor 1.42`) + baris alasan singkat khusus ItemKNN (`Mirip dengan: Toy Story, Aladdin`).
4. **Aksi Tunggal:** Tombol `+ Tambah ke Riwayat` yang langsung menambahkan film itu ke riwayat user dan memperbarui rekomendasi.

### 5.3 Empty, Loading, dan Error States (R-27)
- **Empty State Tab 1 (`N = 0`):** *"Belum ada film yang ditonton. Pilih minimal 1 film di kotak pencarian atau klik salah satu preset di atas untuk melihat transisi dari mode fallback ke rekomendasi personal."* (Tetap menampilkan Top-K populer sebagai bukti cara kerja fallback di `N = 0`).
- **Empty State Tab 2 (Film tidak masuk Top-100 pada `N` ini):** *"Pada N = 32 interaksi latih, film ini belum berhasil masuk Top-100 untuk 1.180 user test (HR\*@100 = 0.00%). Geser slider ke kanan (N ≥ 128) atau ubah preset ke Asymmetric Cosine untuk melihat perubahannya."*
- **Loading State:** Menyebutkan apa yang sedang dimuat (*"Memuat dataset MovieLens-1M dan melatih ItemKNN & EASE^R..."*).
- **Error State (file data tidak ditemukan):** Menyebutkan lokasi file yang dicari (`data/raw/ml-1m.zip` atau `data/raw/ml-1m/ratings.dat`) dan langkah mengunduh/menaruh file.

---

## 6. Checklist Anti-Slop UI (Gate Verifikasi)
- [x] Palet diambil dari `DESIGN.md` (adaptasi IMDb + 7Movies), tanpa gradien biru-ungu.
- [x] Aksen `#F5C518` hanya dipakai pada momen kunci (status Warm, fokus utama).
- [x] Nol emoji dekoratif di seluruh UI.
- [x] Glassmorphism dibatasi hanya pada 1 elemen (dock tab atas).
- [x] Nol kontrol mati (tidak menyalin `Sign in`, `Trailer`, `Ads`, dll.).
- [x] Nol angka fiktif — semua skor, jumlah penonton, dan kurva berasal dari ML-1M & `results/*.csv`.
- [x] Setiap grafik menjawab satu pertanyaan eksplisit di judulnya (*"Pada N berapa HR@10 mulai mendatar?"* dan *"Bagaimana pengaruh shrink & alpha terhadap kemunculan film?"*).
