#!/usr/bin/env bash
# 05_bungkus_hasil.sh · bungkus hasil jadi zip (unduh lewat Jupyter: klik kanan -> Download) dan salin ke Google Drive
cd "$(dirname "$0")"; SINI=$(pwd); source ./config.env
cd "$WORK"; T=$(date +%Y%m%d_%H%M)
"$PYTHON" "$SINI/rekap.py" "$WORK/hasil" > /dev/null 2>&1 || true
cp versi_paket.txt hasil/ 2>/dev/null || true
cp "$SINI/pembagian_data.csv" hasil/ 2>/dev/null || true
# 1) kecil: semua CSV, JSON, log, prediksi uji (tanpa bobot) -> untuk laporan
zip -q -r "HASIL_TA9_TANPA_BOBOT_$T.zip" hasil hasil_smoke latih_terminal.log uji_terminal.log smoke_terminal.log versi_paket.txt -x "*.pt" -x "*.tmp*" 2>/dev/null
# 2) besar: bobot terbaik setiap run (untuk GUI preview dan ekspor ONNX)
zip -q -r -0 "HASIL_TA9_BOBOT_TERBAIK_$T.zip" hasil -i "*terbaik.pt"
ls -lh "$WORK"/HASIL_TA9_*_"$T".zip
if [ -n "${RCLONE_TUJUAN:-}" ]; then rclone copy "$WORK" "$RCLONE_TUJUAN" --include "HASIL_TA9_*_$T.zip" -P; fi
