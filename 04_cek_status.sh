#!/usr/bin/env bash
# 04_cek_status.sh [SEED] · ringkasan kemajuan tanpa mengganggu pelatihan
cd "$(dirname "$0")"; source ./config.env
S="${1:-$SEED}"; H="$WORK/hasil/seed$S"
echo "== GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
echo "== Disk"; df -h /workspace | tail -1
echo "== Proses berjalan: $(pgrep -f '^[^ ]*python[^ ]* -u jalankan_semua.py --(tahap|seed)' >/dev/null && echo YA || echo TIDAK)"
for s in 42 43 44; do echo "== Pelatihan selesai seed $s: $(ls "$WORK"/hasil/seed$s/*/selesai_latih.json 2>/dev/null | wc -l) dari 9"; done
echo "== STATUS seed $S"; tail -n 12 "$H/STATUS.txt" 2>/dev/null
AKTIF=$(ls -td "$H"/*/ 2>/dev/null | head -1)
[ -n "$AKTIF" ] && { echo "== 5 baris terakhir run terbaru: $(basename "$AKTIF")"; tail -n 5 "$AKTIF/log.txt" 2>/dev/null; }
[ -f "$WORK/hasil/STATUS_UJI.txt" ] && { echo "== STATUS UJI"; tail -n 6 "$WORK/hasil/STATUS_UJI.txt"; }
