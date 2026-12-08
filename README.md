# Segmentasi Tumor Otak MRI 2D BRISC dengan Kombinasi Encoder dan Decoder

Kode pelatihan dan pengujian percobaan 1 (P1) Tugas Akhir *Segmentasi Tumor Otak Citra MRI 2D Dataset BRISC dengan Pendekatan Kombinasi Encoder dan Decoder Selektif*.

Ryan Satyawira (NIM 2023131004), Program Studi Teknik Informatika, Universitas Universal (UVERS), Batam.

## Rancangan

Tiga *encoder* dipasangkan dengan tiga *decoder* sehingga terbentuk 9 kombinasi (K1 sampai K9). Semua model dibangun dengan `segmentation-models-pytorch` 0.6.0 dan bobot awal ImageNet.

| | U-Net | MA-Net | DeepLabV3+ |
|---|---|---|---|
| EfficientNet-B0 | K1 | K2 | K3 |
| ResNet-50 | K4 | K5 | K6 |
| ResNet-152 | K7 | K8 | K9 |

Pengaturan pelatihan

- AdamW, *learning rate* 1e-3, *weight decay* 0,01, *batch* 8, maksimal 100 *epoch*
- ReduceLROnPlateau (faktor 0,5, *patience* 3) pada *loss* validasi
- *Early stopping* 15 *epoch* pada macro Dice validasi
- *Loss* Cross Entropy + Dice
- Masukan 224 × 224, citra abu-abu disalin menjadi 3 kanal dan dinormalisasi ImageNet
- Augmentasi *flip* horizontal (p = 0,5) dan rotasi ±15°
- *Mixed precision* bfloat16 saat latih, float32 saat validasi dan uji
- *Seed* 42, 43, 44 dengan pembagian data tetap (`pembagian_data.csv`, 3.235 latih, 571 validasi, 853 uji)

## Hasil P1 (seed 42)

Semua hasil latih, validasi, dan uji ada di folder `hasil_p1_seed42/`.

| | Kombinasi | Epoch terbaik | Dice validasi | Dice uji (CI 95%) | IoU uji | HD95 uji | Dice glioma | Parameter (juta) | GFLOPs |
|---|---|---|---|---|---|---|---|---|---|
| K1 | EfficientNet-B0 + U-Net | 58 | 0,854 | 0,855 (0,842 sampai 0,867) | 0,784 | 8,87 | 0,753 | 6,25 | 2,30 |
| K2 | EfficientNet-B0 + MA-Net | 29 | 0,801 | 0,786 (0,769 sampai 0,802) | 0,703 | 17,41 | 0,666 | 9,09 | 2,20 |
| K3 | EfficientNet-B0 + DeepLabV3+ | 51 | 0,854 | 0,846 (0,833 sampai 0,857) | 0,767 | 8,67 | 0,745 | 4,91 | 1,11 |
| K4 | ResNet-50 + U-Net | 35 | 0,832 | 0,834 (0,820 sampai 0,849) | 0,761 | 11,01 | 0,722 | 32,52 | 8,18 |
| K5 | ResNet-50 + MA-Net | 70 | 0,766 | 0,746 (0,728 sampai 0,763) | 0,656 | 22,18 | 0,589 | 147,44 | 14,27 |
| K6 | ResNet-50 + DeepLabV3+ | 66 | 0,830 | 0,837 (0,823 sampai 0,851) | 0,761 | 9,59 | 0,736 | 26,68 | 7,03 |
| K7 | ResNet-152 + U-Net | 29 | 0,832 | 0,828 (0,813 sampai 0,843) | 0,751 | 12,07 | 0,719 | 67,16 | 15,63 |
| K8 | ResNet-152 + MA-Net | 97 | 0,790 | 0,771 (0,754 sampai 0,786) | 0,684 | 19,20 | 0,629 | 182,08 | 21,71 |
| K9 | ResNet-152 + DeepLabV3+ | 66 | 0,830 | 0,828 (0,813 sampai 0,842) | 0,751 | 10,37 | 0,726 | 61,31 | 14,48 |

Isi folder `hasil_p1_seed42/`

- `REKAP_*.csv` dan `REKAP.txt` ringkasan semua kombinasi
- `ANALISIS_*` interval kepercayaan 95%, selisih berpasangan, analisis per *encoder* dan *decoder*, per bidang irisan dan ukuran tumor, serta grafik Pareto Dice terhadap GFLOPs
- `seed42/<kombinasi>/riwayat_epoch.csv` *loss* latih, *loss* validasi, dan Dice validasi per *epoch*
- `seed42/<kombinasi>/uji_per_citra.csv` dan `uji_ringkasan.json` hasil uji per citra dan ringkasannya
- `seed42/<kombinasi>/prediksi_uji.npz` *mask* prediksi data uji (dipadatkan per bit)
- `seed42/<kombinasi>/kompleksitas_komputasi.json`, `lingkungan.json`, `log.txt` parameter, GFLOPs, waktu inferensi, versi pustaka, dan log pelatihan

Hasil ini baru satu *seed*. Hasil akhir Tugas Akhir memakai 3 *seed* (42, 43, 44). Bobot model (`.pt`) tidak disertakan karena ukurannya besar.

## Dataset

Dataset BRISC 2025 **tidak disertakan** di repositori ini. Unduh dari sumber resminya lalu letakkan sesuai petunjuk di `README_VAST.md`. Berkas `pembagian_data.csv` hanya berisi nama berkas dan pembagian latih, validasi, dan uji supaya hasil dapat diulang.

## Cara menjalankan

Langkah lengkap ada di `README_VAST.md` dan `BRISC_Vast_9kombinasi.ipynb`. Ringkasnya

```bash
bash 00_setup.sh          # paket Python dan bobot ImageNet
bash 01_ambil_data.sh     # ambil dataset dan buat cache
bash 02_smoke_test.sh     # uji coba singkat 9 kombinasi
bash 03_latih.sh 42       # pelatihan seed 42 (ulangi untuk 43 dan 44)
bash 04_cek_status.sh 42  # pantau kemajuan
bash 06_uji.sh --ulang    # pengujian setelah semua pelatihan selesai
bash 05_bungkus_hasil.sh  # bungkus hasil
```

Ubah lokasi data dan folder cadangan di `config.env`. Isi `RCLONE_TUJUAN` dengan remote rclone milik sendiri atau kosongkan bila tidak memakai cadangan Google Drive.

Kebutuhan mesin 1 GPU dengan VRAM minimal 16 GB, CUDA 12.8, disk minimal 60 GB.

## Lisensi

MIT, lihat `LICENSE`.
