#!/usr/bin/env bash
# 06_uji.sh · TAHAP UJI: pengujian 853 citra uji + kompleksitas komputasi + rekap + analisis (bootstrap, Pareto)
#   Dijalankan SETELAH 27 pelatihan (seed 42, 43, 44) selesai, pada mesin GPU yang sama dengan pelatihan.
#   bash 06_uji.sh              -> tahap uji resmi (ditolak bila masih ada pelatihan yang belum selesai)
#   bash 06_uji.sh --sebagian   -> hanya untuk pengecekan sementara (mis. setelah seed 42 saja), JANGAN dipakai di laporan
#   bash 06_uji.sh --ulang      -> hapus hasil uji lama (termasuk hasil --sebagian) lalu uji ulang semuanya
cd "$(dirname "$0")"; SINI=$(pwd); source ./config.env
LOGF="$WORK/uji_terminal.log"; mkdir -p "$WORK"
if pgrep -f "^[^ ]*python[^ ]* -u jalankan_semua.py --(tahap|seed)" >/dev/null; then
  echo "Proses latih/uji masih berjalan. Tunggu sampai selesai."; exit 0; fi
CMD="cd '$SINI' && export HF_HOME='$WORK/hf_cache' HF_HUB_OFFLINE=1 && '$PYTHON' -u jalankan_semua.py --tahap uji $* 2>&1 | tee -a '$LOGF'"
if command -v tmux >/dev/null; then
  tmux kill-session -t uji 2>/dev/null || true
  tmux new-session -d -s uji "$CMD; echo; echo PROSES BERHENTI, lihat ringkasan di atas; bash"
  echo "Tahap uji dimulai di tmux 'uji'. Lihat: tmux attach -t uji | Log: tail -f $LOGF"
else
  nohup bash -c "$CMD" > /dev/null 2>&1 &
  echo "Tahap uji dimulai dengan nohup (PID $!). Log: tail -f $LOGF"
fi
