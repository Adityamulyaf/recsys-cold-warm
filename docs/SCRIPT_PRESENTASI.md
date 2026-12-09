# Script Presentasi: Cold-to-Warm Threshold

Pegangan untuk `Slide 3 - Recommendation Is a Dish Better Served Warm.pdf` (22 slide). Durasi sekitar 13 sampai 15 menit, belum termasuk sesi tanya jawab. Script ini tidak perlu dihafal, cukup dijadikan pegangan.

## Slide 1: Pembuka

Selamat pagi/siang. Kami dari Kelompok 6, yaitu Andre, Firizqi, dan Nurman. Pada kesempatan ini kami akan membahas sebuah paper dari konferensi RecSys 2025.

## Slide 2: Identitas paper

Judul paper ini adalah "Recommendation Is a Dish Better Served Warm". Paper ini ditulis oleh Danil Gusak, Nikita Sukhorukov, dan Evgeny Frolov dari AIRI, Skoltech, dan HSE University. Paper ini merupakan short paper sepanjang 6 halaman yang dipublikasikan pada ACM RecSys ke-19, September 2025, di Praha.

## Slide 3: Masalah

Sebelum melatih model, peneliti biasanya membuang user atau item yang jumlah interaksinya sedikit, misalnya kurang dari 5. Penulis paper memeriksa paper RecSys tahun 2022 sampai 2024. Terdapat 65 paper yang melakukan filtering, dan tidak satu pun yang menjelaskan alasan pemilihan angka batasnya. Bahkan, hanya 6 paper, atau sekitar 9 persen, yang menjelaskan mengapa filtering perlu dilakukan.

Padahal angka ini penting. Jika terlalu besar, data yang sebenarnya berguna ikut terbuang. Jika terlalu kecil, data yang masih berupa noise ikut digunakan.

## Slide 4: Pertanyaan paper

Sebagai analogi, bayangkan seorang pelayan restoran. Ketika pelanggan baru datang sekali, pelayan belum mengetahui seleranya. Setelah pelanggan datang dua puluh kali, pelayan sudah hafal. Paper ini ingin mengetahui: mulai kunjungan keberapa seorang pelanggan sudah dikenal?

Ada dua sudut pandang. User-Based melihat dari sisi user, yaitu seberapa panjang riwayat yang dibutuhkan. Item-Based melihat dari sisi film, yaitu berapa banyak interaksi yang dibutuhkan sebuah film sampai mulai direkomendasikan. Paper ini tidak mengusulkan model baru, melainkan cara untuk mengukur batas tersebut, dan cara ini dapat digunakan untuk model apa pun.

## Slide 5: Metode

Metode ini terdiri dari lima langkah. Pertama, data dibagi berdasarkan waktu pada kuantil 0.9 agar model tidak menggunakan informasi dari masa depan. Kedua, model dasar dilatih menggunakan data sebelum titik waktu tersebut.

Ketiga, data disisakan sebanyak N interaksi secara acak. Tujuannya agar user atau film lama dapat diperlakukan seolah-olah masih baru. Orangnya sama dan jawabannya sama, yang berbeda hanya banyaknya informasi.

Keempat, kualitas rekomendasi diukur untuk setiap nilai N. Kelima, kami mencari bagian grafik dengan kenaikan paling curam. Titik itulah yang menjadi batas antara cold dan warm.

Perbedaan kedua setup: pada User-Based, model tetap dan yang dipotong adalah riwayat user. Pada Item-Based, yang dipotong adalah interaksi satu film, kemudian model dilatih ulang.

## Slide 6: Hasil paper

Menurut paper, user umumnya sudah warm setelah 4 sampai 12 interaksi, sedangkan film setelah 6 sampai 15 interaksi. Angka ini bervariasi tergantung dataset dan model. Untuk MovieLens-1M, ItemKNN memperoleh 4 untuk user dan 9 untuk film, sedangkan EASE memperoleh 5 dan 10. Dua baris berwarna kuning ini akan menjadi pembanding hasil kami.

## Slide 7: Implementasi

Framework ini tidak menghasilkan rekomendasi sendiri, sehingga dibutuhkan model dasar. Kami memilih ItemKNN karena digunakan di paper dan dapat dihitung secara manual, serta EASE sebagai pembanding. Dataset yang digunakan adalah MovieLens-1M karena paling padat dan memiliki angka pembanding di paper. Cara pembagian data, metrik, dan jumlah film sampel pada Item-Based kami samakan dengan paper.

## Slide 8: Contoh perhitungan

Agar lebih mudah dipahami, kami mulai dari data contoh kecil terlebih dahulu, yaitu 6 user dan 6 film.

## Slide 9: Input

Film diberi label A sampai F, dengan total 22 interaksi. Setiap pasangan berarti user menonton film tersebut pada waktu tertentu. Rating tidak digunakan; yang diperhatikan hanya apakah user pernah menonton film itu atau tidak. Data MovieLens-1M memiliki bentuk yang sama: user, film, rating, dan timestamp.

## Slide 10: Preprocessing

Titik waktu GT diambil pada kuantil 0.9 dari seluruh timestamp, yaitu 28.9. Hanya U5 dan U6 yang masih aktif setelah GT, sehingga keduanya menjadi user test. Riwayat U5 adalah A, B, D, dan film yang harus ditebak adalah C, yaitu interaksi pertamanya setelah GT. Riwayat U6 adalah A, F, B, dengan jawaban D.

U1 sampai U4 hanya digunakan untuk training.

## Slide 11: ItemKNN

Ide dasarnya adalah film yang sering ditonton oleh orang yang sama dianggap mirip. Matriks G menghitung berapa user yang menonton dua film sekaligus. Film A dan B sama-sama ditonton oleh 4 orang. Angka ini dibagi dengan akar popularitas masing-masing film agar film populer tidak dianggap mirip dengan semua film. Hasilnya, kemiripan A dan B adalah 0.894.

## Slide 12: Output rekomendasi

Skor sebuah film adalah jumlah kemiripannya dengan film-film di riwayat user. Untuk U5, skor tertinggi dimiliki C, yaitu 1.685, dan C memang jawaban yang benar. Untuk U6, D berada di peringkat pertama dengan skor 1.501, dan jawabannya juga tepat. Film yang sudah ditonton tidak ikut dihitung.

Lalu, bagaimana jika riwayat user lebih pendek?

## Slide 13: User-Based

Model tidak diubah. Dari riwayat user, kami mengambil N film secara acak dengan urutan waktu yang tetap. Jika hanya diberi 1 film, rekomendasi untuk U5 meleset. Jika diberi 2 film, jawaban U5 langsung berada di peringkat pertama. Jika diberi 3 film, jawaban kedua user berada di peringkat pertama.

Nilai NDCG rata-rata naik dari 0.315 menjadi 0.815, lalu menjadi 1. Kenaikan terbesar terjadi dari 1 ke 2 interaksi.

## Slide 14: Deteksi threshold

Untuk menentukan titik tersebut secara otomatis, kami mengukur kemiringan grafik pada setiap potongan. Dari N 1 ke 2, kemiringannya 0.5, sedangkan dari 2 ke 3 hanya 0.185. Potongan paling curam berakhir di N 2, sehingga threshold-nya adalah 2.

Paper tidak menyebutkan lebar potongan maupun titik yang diambil, sehingga kami menggunakan asumsi: lebar 2 pada data contoh, lebar 3 pada ML-1M, dan threshold diambil dari titik terakhir potongan.

## Slide 15: Item-Based

Sekarang dari sisi film. Kami mengambil film B, yang pada data latih ditonton oleh U1, U2, dan U3. Jumlah penontonnya kami sisakan 1, 2, lalu 3, dan model dilatih ulang setiap kali. Terdapat 3 titik evaluasi dari U5 dan U6.

Jika penontonnya hanya 1, film B tidak pernah direkomendasikan. Jika penontonnya 3, film B muncul di semua titik evaluasi. Kemiringan paling curam ada pada potongan 2 ke 3, sehingga threshold-nya adalah 3.

Namun, angka 3 ini berada di ujung grafik karena B memang hanya memiliki 3 penonton. Kami belum melihat bagian grafik yang mendatar, sehingga angka ini belum dapat disebut threshold yang valid. Masalah yang sama juga muncul pada ML-1M.

## Slide 16: Eksperimen ML-1M

Langkah dan kode yang sama kemudian kami jalankan pada data asli MovieLens-1M yang berisi sekitar satu juta interaksi.

## Slide 17: Data ML-1M

Statistik datanya sama persis dengan paper: 6.040 user, 3.706 film, dan sekitar satu juta interaksi. Titik GT jatuh pada 29 Desember 2000, dengan 1.180 user test dan 1.024 user validasi. Hyperparameter dipilih dengan 20 percobaan acak, sama seperti paper, dari rentang yang dipakai Dacrema dan kawan-kawan. Hasilnya, ItemKNN menggunakan k sebesar 406 dan shrink sebesar 28, sedangkan EASE menggunakan lambda sekitar 910.

Pada contoh rekomendasi ini, hampir semua film yang muncul adalah film populer, seperti Forrest Gump dan Star Wars. Hal ini akan penting pada pembahasan berikutnya.

## Slide 18: Hasil User-Based

Garis biru menunjukkan ItemKNN, sedangkan garis putus-putus menunjukkan EASE. Hit Rate ItemKNN naik dari 0.032 pada N 1 menjadi 0.048 pada N 4, lalu hampir mendatar di kisaran 0.05 sampai 0.06. Threshold kami adalah 4, sama dengan paper.

Untuk EASE, kami memperoleh 3, sedangkan paper memperoleh 5. Namun, potongan 1 ke 3 dan potongan 3 ke 5 hampir sama curamnya. Jika potongan kedua yang terpilih, hasilnya tepat 5. Jadi perbedaannya berasal dari aturan pemilihan potongan, bukan dari bentuk grafik.

Jumlah user test tidak terlalu banyak dan pita kepercayaannya saling tumpang tindih, sehingga angka 4 sebaiknya dibaca sebagai "sekitar 4".

## Slide 19: Hasil Item-Based

Pada bagian ini, hasilnya berbeda. Area kuning menunjukkan rentang yang diuji paper, yaitu sampai N 64. Pada rentang ini, tidak ada satu film pun yang masuk top-100, sehingga grafiknya datar di nol dan threshold tidak ditemukan. Sementara itu, paper memperoleh threshold 9, yang ditunjukkan oleh garis merah.

Kami kemudian memperluas pengujian sampai N 512. Film baru mulai muncul pada sekitar 128 sampai 192 interaksi, dan grafiknya masih naik pada N 512. Jadi, yang dapat kami simpulkan hanyalah bahwa threshold film untuk ItemKNN kami paling sedikit 512 interaksi.

## Slide 20: Mengapa hasil Item-Based berbeda

Kami telah memastikan bahwa perbedaan ini bukan kesalahan implementasi. Perhitungan cepat yang kami gunakan menghasilkan nilai yang sama dengan pelatihan ulang penuh; selisihnya hanya pembulatan komputer. Film dengan data lengkap juga tetap direkomendasikan: film terpopuler masuk top-100 pada semua titik evaluasi, film ke-200 pada 59 persen, tetapi film ke-1000 dengan 160 interaksi tidak pernah masuk.

Penyebabnya, ItemKNN cosine sangat condong ke film populer. Skor sebuah film adalah jumlah kemiripannya dengan sekitar 150 film di riwayat user, dan film populer mirip dengan hampir semua film.

Kami juga menguji apakah shrink atau rumus kemiripan penyebabnya. Shrink berpengaruh: tanpa shrink, film mulai muncul di 48 interaksi, bukan 192. Namun pada N 64 hasilnya tetap hampir nol. Sebaliknya, jika kemiripan dibagi lebih kuat dengan popularitas, yaitu asymmetric cosine dengan alfa 1 atau lebih, biasnya terbalik: film yang hanya punya 1 interaksi justru paling sering direkomendasikan, dan grafiknya turun. Jadi kurva paper kemungkinan berada di antara kedua varian ini. Paper tidak menjelaskan varian ItemKNN yang digunakan dan kodenya tidak dapat kami akses, sehingga kami belum dapat memastikannya.

## Slide 21: Kesimpulan

Hasil User-Based kami sesuai dengan paper: user sudah warm setelah sekitar 4 interaksi untuk ItemKNN. Untuk EASE kami memperoleh 3, sedikit di bawah paper, karena dua potongan grafik hampir sama curamnya. Hasil Item-Based belum sesuai. Dengan ItemKNN cosine, film baru muncul setelah 128 sampai 192 interaksi, sedangkan paper memperoleh 9. Uji tambahan menunjukkan bahwa rumus kemiripan bahkan dapat membalik arah grafiknya.

Meskipun demikian, temuan ini sejalan dengan pesan paper. Model yang sama-sama bernama ItemKNN dapat menghasilkan threshold yang sangat berbeda. Oleh karena itu, threshold sebaiknya diukur untuk setiap model dan dataset, bukan ditebak.

Penelitian ini memiliki beberapa keterbatasan: kami hanya menggunakan satu dataset dengan 1.180 user test, lebar window dan filter seen merupakan asumsi kami, dan varian ItemKNN yang digunakan paper tidak diketahui.

## Slide 22: Terima kasih

Demikian presentasi dari kami. Kode dan notebook dapat diakses di repositori GitHub kami. Terima kasih, kami persilakan jika ada pertanyaan.

### Cadangan untuk tanya jawab

- **Mengapa data dipotong?** Agar user dan film lama dapat diperlakukan seolah-olah masih baru. Jika menggunakan user yang benar-benar baru, orangnya berbeda, sehingga perbandingannya tidak adil.
- **Asumsi apa saja yang digunakan?** Lebar window 3 titik (2 pada data contoh), threshold diambil dari titik terakhir window, dan semua film yang pernah ditonton user dikeluarkan dari kandidat rekomendasi.
- **Mengapa hanya menggunakan ML-1M?** Dataset ini paling padat dan memiliki angka pembanding di paper.
- **Mengapa tidak menggunakan leave-one-out?** Cara tersebut dapat membocorkan informasi dari masa depan ke model.
- **Mengapa jumlah film yang dirata-rata semakin sedikit pada N besar?** Yang dihitung hanya film yang memiliki minimal N interaksi. Pada N 512 hanya tersisa 55 film, semuanya film populer, sehingga sebagian kenaikan grafik juga disebabkan oleh perubahan kelompok film tersebut.
- **Apakah shrink sudah diuji selain hasil tuning?** Sudah: shrink 0, 50, dan 427 (hasil tuning), ditambah asymmetric cosine dengan alfa 1 dan 1,5. Semua varian cosine tetap nol di N 64; varian asymmetric membalik arah grafik.
- **Mengapa threshold user dibaca "sekitar 4"?** Confidence interval antar nilai N saling tumpang tindih. Paper juga menuliskan ± 1.4.
