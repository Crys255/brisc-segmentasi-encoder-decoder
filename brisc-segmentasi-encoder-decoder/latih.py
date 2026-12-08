"""Latih, uji, dan ukur kompleksitas komputasi SATU kombinasi encoder-decoder dengan SATU seed.
Aman diputus kapan saja: checkpoint disimpan setiap akhir epoch, menjalankan ulang perintah yang sama akan melanjutkan.

Contoh:
  python latih.py --tahap latih --encoder resnet50 --arch Unet --seed 42 --cache /workspace/ta9/cache/brisc224.npz --keluar /workspace/ta9/hasil/seed42/04_resnet50_Unet
  python latih.py --tahap uji   ... (argumen sama, setelah seluruh 27 pelatihan selesai)
"""
import argparse, json, math, os, platform, socket, sys, time, traceback, warnings, copy
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
from umum import SETTING, KELAS, simpan_json, baca_json, simpan_csv, hd95, dice_iou, ringkas_per_kelas

warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def log(msg, f=None):
    s = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(s, flush=True)
    if f:
        with open(f, "a") as h:
            h.write(s + "\n")


def atur_seed(s):
    import random
    random.seed(s); np.random.seed(s % (2**32)); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


PRESISI = torch.bfloat16   # mixed precision saat latih. float16 membuat MA-Net (PAB) overflow -> NaN; bfloat16 punya rentang float32


def buat_model(enc, arch, bobot="imagenet"):
    import segmentation_models_pytorch as smp
    return getattr(smp, arch)(encoder_name=enc, encoder_weights=bobot, in_channels=3, classes=2)


# ---------------- data di GPU, augmentasi di GPU (tanpa DataLoader -> bebas masalah shared memory) ----------------
class Data:
    def __init__(self, cache, dev, smoke=False, pakai_uji=True):
        z = np.load(cache, allow_pickle=False)
        self.file = z["berkas"]; self.split = z["split"]; self.kelas = z["kelas"]; self.bidang = z["bidang"]
        idx = {s: np.where(self.split == s)[0] for s in ("train", "val", "test")}
        if smoke:                       # sebagian kecil citra, berstrata per kelas, tetap sama setiap kali
            def ambil(ix, per_kelas):
                return np.array(sorted(j for k in KELAS for j in ix[self.kelas[ix] == k][:per_kelas]))
            idx = {"train": ambil(idx["train"], 22), "val": ambil(idx["val"], 10), "test": ambil(idx["test"], 10)}
        if not pakai_uji:                  # tahap latih: data uji sama sekali tidak dimuat
            idx.pop("test")
        self.idx = idx
        semua_img, semua_msk = z["img"], z["msk"]
        self.img = {s: torch.from_numpy(semua_img[i]).to(dev) for s, i in idx.items()}   # uint8 N,H,W
        self.msk = {s: torch.from_numpy(semua_msk[i]).to(dev) for s, i in idx.items()}
        del semua_img, semua_msk
        self.dev = dev
        m = torch.tensor(SETTING["mean"], device=dev).view(1, 3, 1, 1)
        sd = torch.tensor(SETTING["std"], device=dev).view(1, 3, 1, 1)
        self.mean, self.std = m, sd

    def norm(self, x):                    # x: B,1,H,W dalam 0..1 -> 3 kanal ternormalisasi ImageNet
        return (x.repeat(1, 3, 1, 1) - self.mean) / self.std

    def augment(self, x, y, g):
        """Cermin horizontal (p=0,5) lalu rotasi acak -15..15 derajat; citra bilinear, mask tetangga terdekat, isi 0."""
        B = x.shape[0]
        flip = (torch.rand(B, generator=g) < SETTING["peluang_cermin"]).to(self.dev)
        ang = (torch.rand(B, generator=g) * 2 - 1) * SETTING["rotasi_derajat"]
        x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
        y = torch.where(flip.view(B, 1, 1), y.flip(-1), y)
        th = ang * math.pi / 180
        A = torch.zeros(B, 2, 3)
        A[:, 0, 0] = th.cos(); A[:, 0, 1] = -th.sin(); A[:, 1, 0] = th.sin(); A[:, 1, 1] = th.cos()
        grid = F.affine_grid(A.to(self.dev), list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
        return x, y.round().long()

    def batch(self, split, ix, g=None):
        x = self.img[split][ix].float().div(255)[:, None]
        y = self.msk[split][ix].long()
        if g is not None:
            x, y = self.augment(x, y, g)
        return self.norm(x), y


def hitung_loss(logits, y):
    """L_total = L_CE + L_Dice (Persamaan 2.2 sampai 2.4), dihitung dalam float32."""
    lg = logits.float()
    ce = F.cross_entropy(lg, y)
    p = lg.softmax(1)[:, 1]; g = (y == 1).float()
    dice = 1 - (2 * (p * g).sum() + 1.0) / (p.sum() + g.sum() + 1.0)
    return ce + dice, ce, dice


@torch.no_grad()
def prediksi(model, data, split, amp, bs=32):
    model.eval()
    n = len(data.idx[split]); out = []
    for a in range(0, n, bs):
        ix = torch.arange(a, min(a + bs, n), device=data.dev)
        x, _ = data.batch(split, ix)
        with torch.autocast(device_type=data.dev.type, dtype=PRESISI, enabled=amp):
            lg = model(x)
        out.append(lg.float().argmax(1).to(torch.uint8))
    return torch.cat(out)


@torch.no_grad()
def evaluasi_validasi(model, data, bs=32):
    """Loss validasi (dasar ReduceLROnPlateau) dan macro average Dice validasi (dasar early stopping dan bobot terbaik)."""
    model.eval()
    n = len(data.idx["val"]); preds = []; jumlah_loss = 0.0
    for a in range(0, n, bs):
        ix = torch.arange(a, min(a + bs, n), device=data.dev)
        x, y = data.batch("val", ix)
        lg = model(x)                                             # validasi dalam float32 (tanpa autocast)
        loss, _, _ = hitung_loss(lg, y)
        jumlah_loss += loss.item() * len(ix)
        preds.append(lg.float().argmax(1).to(torch.uint8))
    pr = torch.cat(preds).bool(); gt = data.msk["val"].bool()
    inter = (pr & gt).sum((1, 2)).float(); s = pr.sum((1, 2)).float() + gt.sum((1, 2)).float()
    d = torch.where(s == 0, torch.ones_like(s), 2 * inter / s.clamp_min(1)).cpu().numpy()
    kel = data.kelas[data.idx["val"]]
    per = {k: float(d[kel == k].mean()) for k in KELAS}
    return float(np.mean([per[k] for k in KELAS])), per, jumlah_loss / n


# ---------------- checkpoint ----------------
def simpan_ckpt(path, obj):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    prev = path.replace(".pt", "_sebelumnya.pt")
    if os.path.exists(path):
        os.replace(path, prev)
    os.replace(tmp, path)


def muat_ckpt(path):
    for p in (path, path.replace(".pt", "_sebelumnya.pt")):
        if os.path.exists(p):
            try:
                return torch.load(p, map_location="cpu", weights_only=False, mmap=True), p
            except Exception as e:
                print(f"Checkpoint {p} rusak ({e}), mencoba cadangan", flush=True)
    return None, None


# ---------------- tahap 1: pelatihan ----------------
def latih(a, data, dev, out, LOG):
    S = SETTING; amp = S["mixed_precision"] and (dev.type == "cuda" or os.environ.get("UJI_AMP_CPU") == "1") and not a.tanpa_amp
    if amp and dev.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU ini tidak mendukung bfloat16. Pilih GPU generasi Ampere atau lebih baru (RTX 30xx/40xx/50xx, A-series).")
    ck_path = os.path.join(out, "terakhir.pt"); best_path = os.path.join(out, "terbaik.pt")
    hist_path = os.path.join(out, "riwayat_epoch.csv")
    atur_seed(a.seed)
    model = buat_model(a.encoder, a.arch, None if a.tanpa_bobot else "imagenet").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=S["plateau_faktor"], patience=S["plateau_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)      # bfloat16 tidak butuh loss scaling (rentang eksponen sama dengan float32)
    st = dict(epoch=0, best=-1.0, best_epoch=0, bad=0, riwayat=[], waktu_latih_detik=0.0)
    ck, dari = muat_ckpt(ck_path)
    if ck is not None:
        for k in ("encoder", "arch", "seed"):
            assert ck["meta"][k] == getattr(a, k), f"checkpoint milik run lain ({ck['meta']}), hapus folder ini dulu"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        scaler.load_state_dict(ck["scaler"]); st = ck["state"]
        del ck; import gc; gc.collect()                           # bebaskan memori checkpoint sebelum lanjut berlatih
        log(f"MELANJUTKAN dari {os.path.basename(dari)}: epoch {st['epoch']} selesai, Dice validasi terbaik {st['best']:.4f} (epoch {st['best_epoch']})", LOG)
    else:
        log(f"Mulai baru: {a.encoder} + {a.arch}, seed {a.seed}, amp={'bfloat16' if amp else 'mati'}, parameter {sum(p.numel() for p in model.parameters())/1e6:.2f} juta", LOG)
    n = len(data.idx["train"]); B = S["batch"]
    while st["epoch"] < a.epochs and st["bad"] < a.patience:
        ep = st["epoch"] + 1; t0 = time.time()
        g = torch.Generator().manual_seed(a.seed * 1000 + ep)      # urutan data + augmentasi tiap epoch tetap sama walau dilanjutkan
        torch.manual_seed(a.seed * 1000 + ep)
        perm = torch.randperm(n, generator=g)
        model.train(); jl = jc = jd = 0.0; nb = 0; tak_hingga = 0
        for s0 in range(0, n, B):
            ix = perm[s0:s0 + B]
            if len(ix) < 2:                                       # BatchNorm butuh minimal 2 citra
                continue
            x, y = data.batch("train", ix.to(dev), g)
            with torch.autocast(device_type=dev.type, dtype=PRESISI, enabled=amp):
                lg = model(x)
            loss, ce, dl = hitung_loss(lg, y)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                tak_hingga += 1; continue
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            jl += loss.item(); jc += ce.item(); jd += dl.item(); nb += 1
            if a.batas_iterasi and nb >= a.batas_iterasi:
                break
        if nb == 0:
            raise RuntimeError("Semua batch menghasilkan loss tidak hingga (NaN/inf).")
        vd, vper, vloss = evaluasi_validasi(model, data)
        if not (math.isfinite(vd) and math.isfinite(vloss)):
            bn = sum(int((~torch.isfinite(b)).sum()) for nm, b in model.named_buffers() if "running" in nm)
            pw = sum(int((~torch.isfinite(p)).sum()) for p in model.parameters())
            raise RuntimeError(f"Dice atau loss validasi NaN (epoch {ep}, batch tak hingga {tak_hingga}, "
                               f"statistik BatchNorm tak hingga {bn}, bobot tak hingga {pw}).")
        lr_dipakai = opt.param_groups[0]["lr"]
        sch.step(vloss)                                           # Tabel 3.7: ReduceLROnPlateau pada loss validasi
        dt = time.time() - t0; st["waktu_latih_detik"] += dt
        membaik = vd > st["best"]
        if membaik:
            st["best"], st["best_epoch"], st["bad"] = vd, ep, 0
            simpan_ckpt(best_path, {"model": model.state_dict(), "meta": dict(encoder=a.encoder, arch=a.arch, seed=a.seed,
                        epoch=ep, dice_validasi=vd, classes=2, ukuran=S["ukuran"])})
        else:
            st["bad"] += 1
        st["epoch"] = ep
        st["riwayat"].append(dict(epoch=ep, loss=jl / nb, loss_ce=jc / nb, loss_dice=jd / nb, loss_val=vloss, dice_val_macro=vd,
                                  **{f"dice_val_{k}": v for k, v in vper.items()}, lr=lr_dipakai,
                                  batch_loss_tak_hingga=tak_hingga, detik=round(dt, 1), terbaik="ya" if membaik else ""))
        simpan_ckpt(ck_path, {"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                              "scaler": scaler.state_dict(), "state": st,
                              "meta": dict(encoder=a.encoder, arch=a.arch, seed=a.seed)})
        simpan_csv(hist_path, pd.DataFrame(st["riwayat"]))
        keterangan = "TERBAIK" if membaik else f"tanpa perbaikan {st['bad']}/{a.patience}"
        log(f"epoch {ep:3d} | loss {jl/nb:.4f} | loss val {vloss:.4f} | Dice val {vd:.4f} (gl {vper['glioma']:.3f} me {vper['meningioma']:.3f} pi {vper['pituitari']:.3f})"
            f" | lr {lr_dipakai:.2e} | {dt:.0f} dtk | {keterangan}"
            f"{f' | {tak_hingga} batch NaN dilewati' if tak_hingga else ''}", LOG)
        if a.uji_putus and ep == a.uji_putus:
            log(f"UJI PUTUS: proses dihentikan paksa setelah epoch {ep} (meniru instance mati)", LOG)
            os._exit(0)
    alasan = "early stopping" if st["bad"] >= a.patience else "batas epoch"
    info = dict(encoder=a.encoder, arch=a.arch, seed=a.seed, epoch_dijalankan=st["epoch"], epoch_terbaik=st["best_epoch"],
                dice_val_terbaik=st["best"], berhenti_karena=alasan, waktu_latih_menit=round(st["waktu_latih_detik"] / 60, 2),
                mixed_precision=amp, presisi_latih="bfloat16" if amp else "float32", setting=SETTING)
    simpan_json(os.path.join(out, "selesai_latih.json"), info)
    log(f"PELATIHAN SELESAI ({alasan}) | epoch terbaik {st['best_epoch']} | Dice validasi {st['best']:.4f}", LOG)
    return info


# ---------------- tahap 2: pengujian pada data uji ----------------
def uji(a, data, dev, out, LOG):
    ck = torch.load(os.path.join(out, "terbaik.pt"), map_location="cpu", weights_only=False)
    model = buat_model(a.encoder, a.arch, None).to(dev); model.load_state_dict(ck["model"])
    pr = prediksi(model, data, "test", amp=False).cpu().numpy().astype(bool)   # pengujian dalam float32
    gt = data.msk["test"].cpu().numpy().astype(bool)
    ix = data.idx["test"]; rows = []
    for j in range(len(ix)):
        d, iou, tp, fp, fn = dice_iou(pr[j], gt[j])
        rows.append(dict(file=data.file[ix[j]], kelas=data.kelas[ix[j]], bidang=data.bidang[ix[j]],
                         luas_gt_piksel=int(gt[j].sum()), luas_prediksi_piksel=int(pr[j].sum()),
                         dice=d, iou=iou, hd95=hd95(pr[j], gt[j], SETTING["hd95_tanpa_prediksi"]),
                         tanpa_prediksi=int(pr[j].sum() == 0), tp=tp, fp=fp, fn=fn))
    df = pd.DataFrame(rows)
    simpan_csv(os.path.join(out, "uji_per_citra.csv"), df)
    rk = ringkas_per_kelas(df)
    rk.update(epoch_terbaik=ck["meta"]["epoch"], jumlah_citra_uji=int(len(df)), citra_tanpa_prediksi=int(df.tanpa_prediksi.sum()),
              per_bidang={b: float(df[df.bidang == b].dice.mean()) for b in sorted(df.bidang.unique())})
    simpan_json(os.path.join(out, "uji_ringkasan.json"), rk)
    tmp = os.path.join(out, "prediksi_uji.tmp.npz")
    np.savez_compressed(tmp, berkas=np.asarray([str(v) for v in df.file], dtype='U64'), mask_bitpacked=np.packbits(pr, axis=-1), bentuk=np.array(pr.shape))
    os.replace(tmp, os.path.join(out, "prediksi_uji.npz"))
    m = rk["macro"]
    log(f"UJI {len(df)} citra | Dice macro {m['dice']:.4f} | IoU macro {m['iou']:.4f} | HD95 macro {m['hd95']:.2f} px | "
        + " | ".join(f"{k[:2]} {rk['per_kelas'][k]['dice']:.3f}" for k in KELAS), LOG)
    return rk


# ---------------- tahap 3: kompleksitas komputasi ----------------
@torch.no_grad()
def kompleksitas(a, dev, out, LOG):
    model = buat_model(a.encoder, a.arch, None).to(dev).eval()
    ck = torch.load(os.path.join(out, "terbaik.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    for mod in model.modules():
        if hasattr(mod, "set_swish"):
            mod.set_swish(memory_efficient=False)
    S = SETTING["ukuran"]
    par = sum(p.numel() for p in model.parameters())
    from fvcore.nn import FlopCountAnalysis
    fl = FlopCountAnalysis(model, torch.zeros(1, 3, S, S, device=dev))
    fl.unsupported_ops_warnings(False); fl.uncalled_modules_warnings(False)
    gflops = fl.total() / 1e9
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    pem, uk = (2, 5) if a.smoke else (10, 100)
    x1 = torch.randn(1, 3, S, S, device=dev)
    for _ in range(pem):
        model(x1)
    sync(); t = []
    for _ in range(uk):
        t0 = time.perf_counter(); model(x1); sync(); t.append((time.perf_counter() - t0) * 1000)
    bt = 32; x32 = torch.randn(bt, 3, S, S, device=dev)
    pem2, uk2 = (1, 2) if a.smoke else (5, 30)
    for _ in range(pem2):
        model(x32)
    sync(); t0 = time.perf_counter()
    for _ in range(uk2):
        model(x32)
    sync(); thr = bt * uk2 / (time.perf_counter() - t0)
    info = dict(encoder=a.encoder, arch=a.arch, seed=a.seed, parameter=par, parameter_juta=round(par / 1e6, 3),
                gflops_fvcore=round(gflops, 3), waktu_inferensi_ms_rata2=float(np.mean(t)), waktu_inferensi_ms_std=float(np.std(t, ddof=1)),
                waktu_inferensi_ms_median=float(np.median(t)), pemanasan=pem, pengukuran=uk, batch_waktu=1,
                throughput_citra_per_detik=float(thr), batch_throughput=bt, presisi="float32",
                perangkat=torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor())
    simpan_json(os.path.join(out, "kompleksitas_komputasi.json"), info)
    log(f"KOMPLEKSITAS | {par/1e6:.2f} juta parameter | {gflops:.2f} GFLOPs | {np.mean(t):.2f} ms/citra | {thr:.1f} citra/detik", LOG)
    return info


def lingkungan(dev):
    import segmentation_models_pytorch as smp
    d = dict(waktu=time.strftime("%Y-%m-%d %H:%M:%S"), host=socket.gethostname(), python=sys.version.split()[0],
             torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), smp=smp.__version__,
             numpy=np.__version__, perangkat=dev.type)
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        d.update(gpu=p.name, vram_gb=round(p.total_memory / 1e9, 1))
    d.update({k: v for k, v in os.environ.items() if k.startswith(("VAST", "CONTAINER_ID"))})
    try:
        import subprocess
        d["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                         capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True); ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--cache", required=True); ap.add_argument("--keluar", required=True)
    ap.add_argument("--epochs", type=int, default=SETTING["epoch_maks"]); ap.add_argument("--patience", type=int, default=SETTING["patience_es"])
    ap.add_argument("--smoke", action="store_true", help="sebagian kecil citra untuk uji coba")
    ap.add_argument("--batas-iterasi", type=int, default=0, help="(uji coba) batasi iterasi per epoch")
    ap.add_argument("--tanpa-bobot", action="store_true", help="(uji coba tanpa internet) encoder tanpa bobot ImageNet")
    ap.add_argument("--tanpa-amp", action="store_true"); ap.add_argument("--simpan-terakhir", action="store_true",
                    help="jangan hapus terakhir.pt setelah selesai")
    ap.add_argument("--uji-putus", type=int, default=0, help="(uji coba) matikan proses paksa setelah epoch ini")
    ap.add_argument("--tahap", choices=["latih", "uji"], default="latih",
                    help="latih = pelatihan saja; uji = pengujian + kompleksitas komputasi (setelah SELURUH pelatihan selesai)")
    a = ap.parse_args()
    os.makedirs(a.keluar, exist_ok=True); LOG = os.path.join(a.keluar, "log.txt")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    try:
        if not os.path.exists(os.path.join(a.keluar, "lingkungan.json")):
            simpan_json(os.path.join(a.keluar, "lingkungan.json"), lingkungan(dev))
        data = Data(a.cache, dev, a.smoke, pakai_uji=(a.tahap == "uji"))
        log(f"Data: latih {len(data.idx['train'])}, validasi {len(data.idx['val'])}, uji {len(data.idx.get('test', [])) or 'tidak dimuat'} | perangkat {dev} | tahap {a.tahap}", LOG)
        if a.tahap == "latih":
            if not os.path.exists(os.path.join(a.keluar, "selesai_latih.json")):
                latih(a, data, dev, a.keluar, LOG)
            if not a.simpan_terakhir:                              # checkpoint lanjutan tidak dibutuhkan lagi
                for f in ("terakhir.pt", "terakhir_sebelumnya.pt", "terbaik_sebelumnya.pt"):
                    p = os.path.join(a.keluar, f)
                    if os.path.exists(p):
                        os.remove(p)
            log("TAHAP LATIH SELESAI", LOG)
            return 0
        # ---- tahap uji: data uji baru dipakai di sini (Bab III, Pengujian dan Evaluasi) ----
        if not os.path.exists(os.path.join(a.keluar, "selesai_latih.json")):
            raise RuntimeError("Pelatihan run ini belum selesai, pengujian tidak boleh dijalankan.")
        if not os.path.exists(os.path.join(a.keluar, "uji_ringkasan.json")):
            uji(a, data, dev, a.keluar, LOG)
        del data
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if not os.path.exists(os.path.join(a.keluar, "kompleksitas_komputasi.json")):
            kompleksitas(a, dev, a.keluar, LOG)
        r = baca_json(os.path.join(a.keluar, "uji_ringkasan.json")); k = baca_json(os.path.join(a.keluar, "kompleksitas_komputasi.json"))
        simpan_json(os.path.join(a.keluar, "SELESAI.json"), dict(encoder=a.encoder, arch=a.arch, seed=a.seed,
                    dice_macro=r["macro"]["dice"], iou_macro=r["macro"]["iou"], hd95_macro=r["macro"]["hd95"],
                    gflops=k["gflops_fvcore"], parameter_juta=k["parameter_juta"]))
        log("RUN SELESAI (latih + uji)", LOG)
        return 0
    except Exception:
        tb = traceback.format_exc()
        log("GAGAL:\n" + tb, LOG)
        with open(os.path.join(a.keluar, "GAGAL.txt"), "w") as f:
            f.write(tb)
        return 1


if __name__ == "__main__":
    sys.exit(main())
