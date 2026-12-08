#!/usr/bin/env bash
# 03_latih.sh [SEED] · TAHAP LATIH 9 kombinasi untuk satu seed di latar belakang (aman walau browser/laptop ditutup)
#   bash 03_latih.sh        -> seed dari config.env (42)
#   bash 03_latih.sh 43     -> seed 43 dengan setting yang sama (berikutnya 44)
#   Data uji TIDAK dipakai di tahap ini. Pengujian: bash 06_uji.sh setelah seed 42, 43, 44 selesai dilatih.
#   Lihat layar: tmux attach -t latih (keluar tanpa menghentikan: Ctrl+b lalu d) | Log: tail -f $WORK/latih_terminal.log
#   Bila instance mati/restart: jalankan file ini lagi -> run selesai dilewati, run setengah jalan dilanjutkan
set -euo pipefail
cd "$(dirname "$0")"; SINI=$(pwd); source ./config.env
SEED_PAKAI="${1:-$SEED}"; LOGF="$WORK/latih_terminal.log"; mkdir -p "$WORK"
if pgrep -f "^[^ ]*python[^ ]* -u jalankan_semua.py --(tahap|seed)" >/dev/null; then
  echo "Proses latih/uji sudah berjalan (tidak dijalankan dua kali). Log: tail -f $LOGF"; exit 0; fi
CMD="cd '$SINI' && export HF_HOME='$WORK/hf_cache' HF_HUB_OFFLINE=1 && '$PYTHON' -u jalankan_semua.py --tahap latih --seed $SEED_PAKAI 2>&1 | tee -a '$LOGF'"
if command -v tmux >/dev/null && [ "${2:-}" != nohup ]; then
  tmux kill-session -t latih 2>/dev/null || true
  tmux new-session -d -s latih "$CMD; echo; echo PROSES BERHENTI, lihat ringkasan di atas; bash"
  echo "Pelatihan seed $SEED_PAKAI dimulai di tmux 'latih'. Lihat: tmux attach -t latih | Log: tail -f $LOGF"
else
  nohup bash -c "$CMD" > /dev/null 2>&1 &
  echo "Pelatihan seed $SEED_PAKAI dimulai dengan nohup (PID $!). Log: tail -f $LOGF"
fi
