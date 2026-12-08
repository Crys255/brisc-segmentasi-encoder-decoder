"""Unduh bobot ImageNet-1K resmi ketiga encoder ke cache (sekali saja), lalu cek kesembilan kombinasi bisa dirakit."""
import os, sys
import torch
import segmentation_models_pytorch as smp
from umum import KOMBINASI

print("HF_HOME =", os.environ.get("HF_HOME"))
for enc in sorted({e for e, _ in KOMBINASI}):
    smp.Unet(encoder_name=enc, encoder_weights="imagenet", in_channels=3, classes=2)
    print("bobot ImageNet OK:", enc, flush=True)
x = torch.zeros(2, 3, 224, 224)
for enc, arch in KOMBINASI:
    m = getattr(smp, arch)(encoder_name=enc, encoder_weights="imagenet", in_channels=3, classes=2).eval()
    with torch.no_grad():
        y = m(x)
    assert tuple(y.shape) == (2, 2, 224, 224), y.shape
    print(f"rakit OK: {enc:16s} {arch:14s} {sum(p.numel() for p in m.parameters())/1e6:7.2f} juta parameter", flush=True)
print("SEMUA BOBOT DAN KOMBINASI SIAP")
