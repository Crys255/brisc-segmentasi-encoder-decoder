#!/usr/bin/env bash
# 00_setup.sh · pasang semua kebutuhan di instance Vast (sekali saja, +-10 menit)
set -euo pipefail
cd "$(dirname "$0")"; source ./config.env
mkdir -p "$WORK" "$DATA"
echo "== 1. GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
BEBAS=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
echo "   Sisa disk di $WORK: ${BEBAS} GB"
if [ "$BEBAS" -lt 40 ]; then
  echo "!!! Disk kurang dari 40 GB. Destroy lalu sewa ulang dengan Disk Space minimal 60 GB."; [ "${PAKSA_DISK:-0}" = "1" ] || exit 1
fi
echo "== 2. Paket sistem (unzip, zip, tmux, rclone)"
if command -v apt-get >/dev/null; then (apt-get update -qq && apt-get install -y -qq unzip zip tmux curl >/dev/null) || true; fi
command -v rclone >/dev/null || curl -fsSL https://rclone.org/install.sh | bash
echo "== 3. Python 3.12 + PyTorch 2.11.0 (CUDA 12.8) + segmentation_models_pytorch 0.6.0"
if ! command -v uv >/dev/null; then
  python3 -m pip install -q --upgrade uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv 2>/dev/null \
    || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
uv pip install -q -p "$VENV/bin/python" torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -p "$VENV/bin/python" -r requirements.txt
uv pip freeze -p "$VENV/bin/python" > "$WORK/versi_paket.txt"
echo "== 4. Cek PyTorch melihat GPU"
"$VENV/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch tidak melihat GPU. Pilih mesin dengan Max CUDA >= 12.8."
x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16); (x @ x).sum().item(); torch.cuda.synchronize()
print("OK:", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0),
      f"| {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
PY
echo "== 5. Unduh bobot ImageNet-1K ketiga encoder dan cek 9 kombinasi"
HF_HOME="$WORK/hf_cache" "$VENV/bin/python" siapkan_bobot.py
echo; echo "SETUP SELESAI. Berikutnya: bash 01_ambil_data.sh"
