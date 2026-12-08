#!/usr/bin/env bash
# 01_ambil_data.sh · ambil dataset BRISC (rclone dari Google Drive, atau zip/folder yang sudah ada di Vast),
#                    periksa jumlah berkas, lalu buat cache 224 x 224 sesuai pembagian data Tabel 3.2
set -euo pipefail
cd "$(dirname "$0")"; source ./config.env
mkdir -p "$DATA" "$WORK/cache"
if [ -n "$(find "$DATA" -maxdepth 4 -type d -name segmentation_task 2>/dev/null | head -1)" ]; then
  echo "Dataset sudah ada di $DATA, tidak diunduh ulang"
elif [ -f "$DRIVE_DATASET" ]; then
  echo "Memakai berkas lokal $DRIVE_DATASET"; unzip -q -o "$DRIVE_DATASET" -d "$DATA"
elif [ -d "$DRIVE_DATASET" ]; then
  echo "Memakai folder lokal $DRIVE_DATASET"; DATA="$DRIVE_DATASET"
elif ! rclone listremotes | grep -qx "${DRIVE_DATASET%%:*}:"; then
  echo "Remote rclone '${DRIVE_DATASET%%:*}' belum ada (cek: rclone listremotes, nama peka huruf besar/kecil)."; exit 1
elif [[ "$DRIVE_DATASET" == *.zip ]]; then
  rclone copy "$DRIVE_DATASET" "$DATA/_zip" -P --drive-acknowledge-abuse
  unzip -q -o "$DATA/_zip/$(basename "$DRIVE_DATASET")" -d "$DATA"
else
  rclone copy "$DRIVE_DATASET" "$DATA/$(basename "$DRIVE_DATASET")" -P --transfers 16 --checkers 16 --fast-list
fi
SEG=$(find "$DATA" -maxdepth 4 -type d -name segmentation_task | head -1)
[ -n "$SEG" ] || { echo "Folder segmentation_task tidak ditemukan di $DATA. Cek isi DRIVE_DATASET."; exit 1; }
hit() { find "$SEG/$1" -maxdepth 1 -type f -name "$2" | wc -l; }
a=$(hit train/images "*.jpg"); b=$(hit train/masks "*.png"); c=$(hit test/images "*.jpg"); d=$(hit test/masks "*.png")
echo "segmentation_task: $SEG"
echo "latih: $a citra, $b mask | uji: $c citra, $d mask   (seharusnya 3933, 3933, 860, 860)"
if ! { [ "$a" = 3933 ] && [ "$b" = 3933 ] && [ "$c" = 860 ] && [ "$d" = 860 ]; }; then
  echo "JUMLAH BERKAS TIDAK SESUAI. Jangan lanjut dulu, cek dataset di Drive."; exit 1; fi
"$PYTHON" siapkan_data.py "$SEG" "$WORK/cache/brisc224.npz"
echo "Berikutnya: bash 02_smoke_test.sh"
