# Script Presentasi: Cold-to-Warm Threshold

Sekitar 12 sampai 15 menit bicara, belum termasuk tanya jawab. Nggak usah dihafal, cukup buat pegangan.

## Slide 1: Pembuka

Halo semuanya, kami dari kelompok [nama kelompok]. Kami mau bahas paper "Recommendation Is a Dish Better Served Warm" dari RecSys 2025.

Pertanyaannya simpel: butuh berapa interaksi sampai sistem rekomendasi beneran "kenal" sama seorang user atau sebuah film?

## Slide 2: Masalah

Biasanya sebelum melatih model, peneliti buang dulu user atau item yang interaksinya sedikit, misalnya yang kurang dari 5. Penulis paper ngecek 65 paper RecSys yang ngelakuin ini, dan nggak ada satu pun yang jelasin kenapa milih angka itu.

Padahal angkanya penting. Kalau kegedean, data yang berguna ikut kebuang. Kalau kekecilan, data yang masih noise ikut kepakai.

## Slide 3: Pertanyaan paper

Bayangin pelayan restoran. Pelanggan yang baru dateng sekali, pelayan belum tau seleranya. Kalau udah dua puluh kali, pelayan udah hafal. Nah, paper ini pengen tau: mulai kunjungan ke berapa pelanggan udah dikenal?

Ada dua sudut pandang. User-Based ngeliat dari sisi user, Item-Based dari sisi film. Paper ini nggak bikin model baru, tapi bikin cara buat ngukur angka batas itu.

## Slide 4: Metode

Alurnya ada lima langkah. Pertama, data dibagi berdasarkan waktu, biar model nggak ngintip masa depan. Terus kami latih model biasa.

Abis itu datanya kami potong jadi N interaksi. Tujuannya biar user atau film lama bisa dibikin seolah-olah masih baru. Orangnya sama, jawabannya sama, yang beda cuma banyaknya informasi.

Kualitas rekomendasinya diukur buat tiap N, terus kami cari bagian grafik yang naiknya paling curam. Di situlah batas antara cold dan warm.

## Slide 5: Hasil paper

Di paper, user rata-rata udah warm setelah 4 sampai 12 interaksi, film setelah 6 sampai 15. Angkanya beda-beda tergantung dataset dan model. Buat MovieLens-1M pakai ItemKNN, paper dapet 4 buat user dan 9 buat film. Angka ini yang nanti kami bandingin.

## Slide 6: Pilihan kami

Framework ini nggak ngasih rekomendasi sendiri, jadi kami butuh model dasar. Kami pilih ItemKNN karena dipakai di paper dan bisa dihitung pakai tangan, terus EASE buat pembanding. Datasetnya MovieLens-1M.

Biar gampang diikutin, kami mulai dari data mainan dulu.

## Slide 7: Data mainan

Ada 6 user dan 6 film, A sampai F. Tiap baris artinya user nonton film itu di waktu tertentu. Ratingnya nggak dipakai, cuma pernah nonton atau nggak. MovieLens-1M bentuknya juga kayak gini.

## Slide 8: Split

Kami ambil titik waktu GT di kuantil 0.9, hasilnya 28.9. U5 sama U6 masih aktif setelah GT, jadi mereka user test. Riwayat U5 itu A, B, D, dan yang harus ditebak C. U6 riwayatnya A, F, B, jawabannya D.

## Slide 9: ItemKNN

Idenya: film yang sering ditonton orang yang sama, dianggap mirip. A sama B sama-sama ditonton 4 orang. Angka ini kami bagi sama akar popularitas tiap film, biar film populer nggak mirip sama semuanya. Hasilnya, kemiripan A dan B itu 0.894.

## Slide 10: Rekomendasi

Skor sebuah film itu jumlah kemiripannya sama film-film di riwayat user. Buat U5, skor paling tinggi C, dan C memang jawabannya. U6 juga pas, D di peringkat pertama.

Terus gimana kalau riwayatnya lebih pendek?

## Slide 11: User-Based

Modelnya tetap, yang kami potong riwayatnya. Kalau cuma dikasih 1 film, U5 meleset. Dikasih 2 film, C langsung di peringkat pertama. Dikasih 3, dua-duanya pas.

NDCG-nya naik dari 0.315 ke 0.815, terus ke 1. Lonjakan paling gede ada di 1 ke 2 interaksi.

## Slide 12: Sliding window

Buat nyari titik itu secara otomatis, kami ukur kemiringan grafiknya per potongan. Dari N 1 ke 2 kemiringannya 0.5, dari 2 ke 3 cuma 0.185. Potongan paling curam berakhir di N 2, jadi threshold-nya 2.

Paper nggak nyebutin lebar potongannya dan titik mana yang diambil, jadi ini asumsi kami: 3 titik buat ML-1M, dan yang diambil titik terakhirnya.

## Slide 13: Item-Based

Sekarang dari sisi film. Kami ambil film B, yang di data latih ditonton U1, U2, dan U3. Penontonnya kami sisain 1, 2, terus 3, dan modelnya dilatih ulang tiap kali.

Kalau penontonnya cuma 1, B nggak pernah direkomendasiin. Kalau 3, B muncul di semua titik evaluasi. Jadi film juga butuh cukup interaksi dulu sebelum mulai direkomendasiin.

## Slide 14: Masuk ke ML-1M

Langkah yang sama, pakai kode yang sama, kami jalanin di data asli MovieLens-1M yang isinya sejuta interaksi.

## Slide 15: Data ML-1M

Statistiknya sama kayak di paper: 6.040 user, 3.706 film. User test-nya ada 1.180. Hyperparameter-nya dipilih lewat validasi.

Di contoh rekomendasi ini, hampir semua yang muncul film populer. Ini nanti penting.

## Slide 16: Hasil User-Based

Hit Rate naik dari N 1 sampai N 4, abis itu hampir datar. Threshold kami 4, paper juga 4. Buat EASE kami dapet 4 sampai 5, paper 5. Jadi bagian ini cocok.

Cuma, user test-nya nggak terlalu banyak, jadi angka 4 lebih pas dibaca "sekitar 4".

## Slide 17: Hasil Item-Based

Nah, di sini hasilnya beda. Sampai N 64, nggak ada satu film pun yang masuk top-100. Kami coba perluas sampai 512. Film baru mulai muncul di sekitar 100 sampai 200 interaksi, dan grafiknya masih naik. Jadi threshold-nya belum ketemu, padahal paper dapet 9.

## Slide 18: Kenapa beda

Kami udah pastiin ini bukan bug. Film yang datanya banyak tetap direkomendasiin dengan normal.

Dugaan kami, ItemKNN kami condong banget ke film populer. Film populer mirip sama hampir semua film, jadi skornya selalu numpuk. Shrink yang kami pakai juga ngecilin kemiripan film yang penontonnya sedikit. Paper nggak jelasin detail ItemKNN-nya, dan kodenya nggak bisa kami akses, jadi dugaan ini belum bisa kami pastiin.

## Slide 19: Kesimpulan

User-Based kami cocok sama paper: user udah warm setelah sekitar 4 interaksi. Item-Based nggak cocok, film kami butuh ratusan interaksi.

Tapi justru ini nyambung sama pesan paper. Model yang sama-sama namanya ItemKNN aja bisa ngasih angka yang jauh beda. Jadi threshold itu harusnya diukur, bukan ditebak.

## Slide 20: Penutup

Sekian dari kami. Kode sama notebook-nya ada di GitHub. Makasih, silakan kalau ada pertanyaan.

### Cadangan buat tanya jawab

- **Kenapa datanya dipotong?** Biar user dan film lama bisa dibikin seolah-olah baru. Kalau pakai user yang beneran baru, orangnya beda, jadi nggak adil kalau dibandingin.
- **Asumsinya apa aja?** Lebar window 3 titik, threshold diambil dari titik terakhir window, dan semua film yang pernah ditonton user dibuang dari kandidat.
- **Kenapa cuma ML-1M?** Paling padat, dan ada angka pembandingnya di paper.
- **Kenapa nggak pakai leave-one-out?** Bisa bocorin masa depan ke model.
