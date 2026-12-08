"""Bagian bersama: daftar kombinasi, setting pelatihan, praproses, metrik, dan penyimpanan aman."""
import os, json, math, hashlib
import numpy as np

# ===================== RANCANGAN PENELITIAN (Tabel 3.3 sampai 3.7 proposal) =====================
# Urutan dari kombinasi paling ringan ke paling berat.
KOMBINASI = [
    ("efficientnet-b0", "Unet"), ("efficientnet-b0", "MAnet"), ("efficientnet-b0", "DeepLabV3Plus"),
    ("resnet50", "Unet"), ("resnet50", "MAnet"), ("resnet50", "DeepLabV3Plus"),
    ("resnet152", "Unet"), ("resnet152", "MAnet"), ("resnet152", "DeepLabV3Plus"),
]
SEED_PENELITIAN = (42, 43, 44)          # seed 42 dulu, lalu 43 dan 44 dengan setting yang sama
SETTING = dict(
    ukuran=224, batch=8, lr=1e-3, weight_decay=0.01,          # AdamW, beta dan eps bawaan PyTorch
    epoch_maks=100, patience_es=15,                           # early stopping pada Dice validasi
    plateau_faktor=0.5, plateau_patience=3,                   # ReduceLROnPlateau pada loss validasi (Tabel 3.7)
    mixed_precision=True, presisi_campuran="bfloat16 saat latih; validasi dan uji float32", rotasi_derajat=15.0, peluang_cermin=0.5,
    hd95_tanpa_prediksi=100.0, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
    split_seed=42,                                            # pembagian validasi tetap, tidak ikut seed pelatihan
)
KELAS = ("glioma", "meningioma", "pituitari")


def nama_run(i, enc, arch):
    return f"{i+1:02d}_{enc}_{arch}"


def daftar_run():
    return [(nama_run(i, e, a), e, a) for i, (e, a) in enumerate(KOMBINASI)]


# ===================== penyimpanan aman (tidak rusak walau listrik/instance mati) =====================
def simpan_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def baca_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def simpan_csv(path, df):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def md5_berkas(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ===================== metrik per citra =====================
def _tepi(m):
    from scipy import ndimage
    if not m.any():
        return m
    er = ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)
    return m & ~er


def hd95(pred, gt, nilai_kosong=100.0):
    """HD95 (piksel) = maks(P95 jarak tepi prediksi->GT, P95 jarak tepi GT->prediksi). Persamaan (2.8)."""
    from scipy import ndimage
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float(nilai_kosong)
    tp, tg = _tepi(p), _tepi(g)
    dg = ndimage.distance_transform_edt(~tg)
    dp = ndimage.distance_transform_edt(~tp)
    return float(max(np.percentile(dg[tp], 95), np.percentile(dp[tg], 95)))


def dice_iou(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    if tp + fp + fn == 0:
        return 1.0, 1.0, tp, fp, fn
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn), tp, fp, fn


def ringkas_per_kelas(df, kolom=("dice", "iou", "hd95")):
    """Rata-rata per kelas, macro average (bobot sama) dan weighted average (bobot jumlah citra)."""
    out = {"per_kelas": {}, "macro": {}, "weighted": {}, "semua_citra": {}}
    n = df.groupby("kelas").size()
    for k in KELAS:
        d = df[df.kelas == k]
        out["per_kelas"][k] = {"n": int(len(d)), **{c: float(d[c].mean()) for c in kolom},
                               **{c + "_std": float(d[c].std(ddof=1)) if len(d) > 1 else 0.0 for c in kolom}}
    for c in kolom:
        m = np.array([out["per_kelas"][k][c] for k in KELAS if out["per_kelas"][k]["n"] > 0])
        w = np.array([out["per_kelas"][k]["n"] for k in KELAS if out["per_kelas"][k]["n"] > 0], float)
        out["macro"][c] = float(m.mean())
        out["weighted"][c] = float((m * w).sum() / w.sum())
        out["semua_citra"][c] = float(df[c].mean())
    return out
