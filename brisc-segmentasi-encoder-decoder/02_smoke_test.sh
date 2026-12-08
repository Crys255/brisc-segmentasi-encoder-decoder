#!/usr/bin/env bash
# 02_smoke_test.sh · uji coba singkat 9 kombinasi (66 citra latih, 2 epoch, termasuk uji putus lalu melanjutkan)
cd "$(dirname "$0")"; source ./config.env
export HF_HOME="$WORK/hf_cache" HF_HUB_OFFLINE=1
SEED_PAKAI="${1:-$SEED}"
rm -rf "$WORK/hasil_smoke/seed$SEED_PAKAI"
"$PYTHON" -u jalankan_semua.py --seed "$SEED_PAKAI" --smoke 2>&1 | tee "$WORK/smoke_terminal.log"
