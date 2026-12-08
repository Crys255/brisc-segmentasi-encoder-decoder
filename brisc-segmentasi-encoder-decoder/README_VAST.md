# Pelatihan 9 kombinasi encoder-decoder BRISC di Vast.ai

Paket ini melatih **9 kombinasi** (EfficientNet-B0, ResNet-50, ResNet-152 × U-Net, MA-Net, DeepLabV3+) dengan **satu seed per putaran**.
Seed penelitian: **42** (sekarang), lalu **43** dan **44** dengan setting yang sama persis.

## Setting yang dikunci (sesuai Tabel 3.7 proposal)
| Komponen | Nilai |
|---|---|
| Optimizer | AdamW (beta, eps bawaan PyTorch), lr 0,001, weight decay 0,01 |
| Batch / epoch maks | 8 / 100 |
| Penjadwalan | ReduceLROnPlateau pada loss validasi, faktor 0,5, patience 3 |
| Early stopping dan bobot terbaik | patience 15 epoch pada Dice validasi (macro average per kelas) |
| Loss | Cross-entropy + Dice loss |
| Presisi | Mixed precision bfloat16 saat latih (float16 membuat MA-Net overflow menjadi NaN), float32 saat validasi, uji, dan pengukuran |
| Data | latih 3.235, validasi 571, uji 853 (`pembagian_data.csv`, tidak berubah antar seed) |
| Praproses | abu-abu, 224 × 224 bilinear, 3 kanal, normalisasi ImageNet; mask tetangga terdekat, ambang 127 |
| Augmentasi latih | cermin horizontal p = 0,5 lalu rotasi acak −15° sampai 15° |
| Bobot awal | ImageNet-1K resmi dari segmentation_models_pytorch 0.6.0, decoder acak |

Seed mengatur bobot awal decoder, urutan data, dan augmentasi. Pembagian data validasi **tidak** ikut seed (selalu split seed 42), jadi ketiga seed memakai data yang sama.

## Aman bila terputus
- Checkpoint `terakhir.pt` disimpan **setiap akhir epoch** (ditulis ke berkas sementara lalu diganti, ada cadangan `terakhir_sebelumnya.pt`).
- Bobot terbaik `terbaik.pt` disimpan setiap Dice validasi membaik.
- Urutan data dan augmentasi tiap epoch ditentukan dari (seed, epoch), jadi epoch yang dilanjutkan **sama persis** dengan bila tidak terputus.
- Menjalankan ulang `bash 03_latih.sh` → run yang selesai dilewati, run setengah jalan dilanjutkan dari epoch terakhir yang tersimpan. Yang hilang paling banyak satu epoch yang sedang berjalan.
- Bila proses macet 45 menit atau gagal, otomatis dicoba ulang sampai 3 kali (melanjutkan dari checkpoint).
- Setiap run selesai disalin otomatis ke Google Drive (`RCLONE_TUJUAN`).

## Dua tahap, sesuai Bab III
1. **Tahap latih** (`bash 03_latih.sh 42`, lalu 43, lalu 44): hanya data latih dan validasi yang dimuat. Data uji tidak disentuh.
2. **Tahap uji** (`bash 06_uji.sh`): baru boleh setelah **27 pelatihan** selesai, pada mesin GPU yang sama. Skrip menolak sendiri bila masih ada pelatihan yang belum selesai.
   `bash 06_uji.sh --sebagian` hanya untuk mengecek sementara (bukan untuk laporan); sebelum tahap uji resmi jalankan `bash 06_uji.sh --ulang`.

## Isi folder hasil: `/workspace/ta9/hasil/seed42/<nn>_<encoder>_<decoder>/`
| Berkas | Isi |
|---|---|
| `log.txt` | log lengkap tiap epoch (loss latih, loss validasi, Dice validasi per kelas, learning rate) |
| `riwayat_epoch.csv` | loss, Dice validasi per kelas, learning rate, detik per epoch |
| `terbaik.pt` | bobot terbaik (dipakai GUI preview / ekspor ONNX) |
| `selesai_latih.json` | epoch terbaik, alasan berhenti, lama pelatihan |
| `uji_per_citra.csv` | Dice, IoU, HD95, luas tumor, kelas, bidang irisan setiap citra uji |
| `uji_ringkasan.json` | rata-rata per kelas, macro, weighted, per bidang irisan |
| `prediksi_uji.npz` | mask prediksi 853 citra uji (untuk gambar Bab IV dan bootstrap) |
| `kompleksitas_komputasi.json` | parameter, GFLOPs (fvcore), waktu inferensi (10 pemanasan + 100 pengukuran, batch 1), throughput (batch 32) |
| `lingkungan.json` | GPU, driver, versi Python/PyTorch/smp, ID mesin Vast |
| `SELESAI.json` | penanda run selesai + ringkasan |

Berkas `uji_*`, `prediksi_uji.npz`, `kompleksitas_komputasi.json`, dan `SELESAI.json` baru muncul setelah tahap uji.

Di `/workspace/ta9/hasil/` setelah tahap uji: `REKAP_semua_run.csv`, `REKAP_rata2_seed.csv` (rata-rata, simpangan baku, minimum, maksimum antar seed), `REKAP_per_encoder_decoder.csv`, `ANALISIS_kombinasi_ik95.csv` (interval kepercayaan 95% bootstrap), `ANALISIS_selisih_pasangan.csv`, `ANALISIS_per_encoder_decoder.csv`, `ANALISIS_bidang_dan_ukuran_tumor.csv`, `ANALISIS_grafik_pareto_dice_gflops.png`, `ANALISIS_RINGKASAN.txt`.

## Langkah demi langkah
Lihat notebook `BRISC_Vast_9kombinasi.ipynb` (jalankan sel berurutan).

1. **Sewa mesin** (Ryan, di vast.ai): 1 GPU ≥ 16 GB VRAM, Max CUDA ≥ 12.8, disk ≥ 60 GB, RAM ≥ 32 GB, on-demand, template PyTorch/Jupyter.
2. **Unggah** `vast_train_9kombinasi.zip` ke `/workspace` lewat Jupyter.
3. **Sel 1–3b**: cek mesin, ekstrak, hubungkan rclone, isi lokasi dataset dan seed.
4. **Sel 4** (setup) → harus berakhir `SETUP SELESAI`. **Lapor ke Claude bila gagal.**
5. **Sel 5** (data) → harus `DATA SIAP` dengan pembagian 3235 / 571 / 853. **Lapor bila jumlah berbeda.**
6. **Sel 6** (uji coba) → harus `9 dari 9 run OK. SEMUA AMAN`. **Lapor hasil + perkiraan waktu.**
7. **Sel 7** (tahap latih seed 42). Laptop boleh ditutup.
8. **Sel 8** kapan saja untuk memantau. **Lapor setelah run pertama selesai** (kirim isi STATUS.txt).
9. **Sel 9–10** setelah 9 dari 9 selesai: bungkus dan unduh zip, cek salinan di Drive.
10. Seed 43 dan 44: ubah `SEED` di sel 3b, jalankan sel 3b dan sel 7 lagi. Usahakan instance (mesin) yang sama.
11. **Sel 8b** (tahap uji) setelah 27 pelatihan selesai. **Lapor isi `ANALISIS_RINGKASAN.txt`.**
