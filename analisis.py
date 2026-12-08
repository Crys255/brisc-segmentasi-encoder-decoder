"""Analisis setelah tahap uji (Bab III, Analisis Statistik): python analisis.py <WORK>/hasil --seeds 42 43 44
- Dice per citra = rata-rata dari seed yang tersedia (Åkesson et al., 2024)
- Interval kepercayaan 95% macro Dice dengan bootstrap 1.000 kali, pengambilan ulang per kelas (Christodoulou et al., 2024)
- Selisih Dice antarpasangan dengan pengambilan acak yang sama; interval memuat nol = belum terbukti berbeda (Gu et al., 2026)
- Rata-rata per encoder dan per decoder, urutan decoder pada setiap encoder
- Dice per bidang irisan dan per ukuran tumor (tiga kelompok sama banyak menurut persentase luas tumor)
- Optimal Pareto antara Dice macro average dan GFLOPs (Menghani, 2023), beserta grafiknya"""
import argparse, os, itertools
import numpy as np, pandas as pd
from umum import daftar_run, baca_json, simpan_csv, KELAS

B, SEED_BOOT = 1000, 42


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("akar"); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    kom, D, info = [], [], []
    acuan = None
    for nama, enc, arch in daftar_run():
        dfs = []
        for s in a.seeds:
            f = os.path.join(a.akar, f"seed{s}", nama, "uji_per_citra.csv")
            if os.path.exists(f):
                dfs.append(pd.read_csv(f).set_index("file").sort_index())
        if len(dfs) != len(a.seeds):
            print(f"  {nama}: hasil uji belum lengkap untuk seed {a.seeds}, dilewati"); continue
        if acuan is None:
            acuan = dfs[0][["kelas", "bidang", "luas_gt_piksel"]]
        for d in dfs:
            assert list(d.index) == list(acuan.index), "daftar citra uji berbeda antarrun"
        dice = np.mean([d.dice.values for d in dfs], axis=0)
        iou = np.mean([d.iou.values for d in dfs], axis=0); hd = np.mean([d.hd95.values for d in dfs], axis=0)
        ks = [baca_json(os.path.join(a.akar, f"seed{s}", nama, "kompleksitas_komputasi.json")) for s in a.seeds]
        kom.append(nama); D.append(dice)
        info.append(dict(kombinasi=nama, encoder=enc, decoder=arch, dice_per_citra=dice, iou_per_citra=iou, hd95_per_citra=hd,
                         gflops=ks[0]["gflops_fvcore"], parameter_juta=ks[0]["parameter_juta"],
                         ms_per_citra=float(np.mean([k["waktu_inferensi_ms_rata2"] for k in ks])),
                         citra_per_detik=float(np.mean([k["throughput_citra_per_detik"] for k in ks]))))
    if not kom:
        print("Belum ada hasil uji untuk dianalisis."); return
    D = np.array(D); kelas = acuan.kelas.values
    ix_kelas = [np.where(kelas == k)[0] for k in KELAS if (kelas == k).any()]
    macro = lambda M, ixs: np.mean([M[:, ix].mean(1) for ix in ixs], axis=0)
    titik = macro(D, ix_kelas)
    rng = np.random.default_rng(SEED_BOOT); boot = np.zeros((B, len(kom)))
    for b in range(B):
        boot[b] = macro(D, [rng.choice(ix, size=len(ix), replace=True) for ix in ix_kelas])
    ci = pd.DataFrame(dict(kombinasi=kom, encoder=[i["encoder"] for i in info], decoder=[i["decoder"] for i in info],
                           dice_macro=titik, ik95_bawah=np.percentile(boot, 2.5, axis=0), ik95_atas=np.percentile(boot, 97.5, axis=0),
                           iou_macro=macro(np.array([i["iou_per_citra"] for i in info]), ix_kelas),
                           hd95_macro=macro(np.array([i["hd95_per_citra"] for i in info]), ix_kelas),
                           parameter_juta=[i["parameter_juta"] for i in info], gflops=[i["gflops"] for i in info],
                           ms_per_citra=[i["ms_per_citra"] for i in info], citra_per_detik=[i["citra_per_detik"] for i in info]))
    rows = []
    for i, j in itertools.combinations(range(len(kom)), 2):
        d = boot[:, i] - boot[:, j]; lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(kombinasi_a=kom[i], kombinasi_b=kom[j], selisih_dice=titik[i] - titik[j], ik95_bawah=lo, ik95_atas=hi,
                         kesimpulan="konsisten berbeda" if (lo > 0 or hi < 0) else "belum terbukti berbeda"))
    sel = pd.DataFrame(rows)
    # per komponen
    pk = []
    for kolom in ("encoder", "decoder"):
        g = ci.groupby(kolom)[["dice_macro", "iou_macro", "hd95_macro", "gflops", "ms_per_citra"]].mean()
        for k, r in g.iterrows():
            pk.append(dict(faktor=kolom, komponen=k, **r.to_dict()))
    pk = pd.DataFrame(pk)
    rentang = {f: float(pk[pk.faktor == f].dice_macro.max() - pk[pk.faktor == f].dice_macro.min()) for f in ("encoder", "decoder")}
    urutan = {e: " > ".join(ci[ci.encoder == e].sort_values("dice_macro", ascending=False).decoder) for e in ci.encoder.unique()}
    # bidang dan ukuran tumor
    persen = acuan.luas_gt_piksel.values / (224 * 224) * 100
    ukuran = pd.qcut(persen, 3, labels=["kecil", "sedang", "besar"])
    bu = []
    for n, d in zip(kom, D):
        r = dict(kombinasi=n)
        for b in sorted(acuan.bidang.unique()):
            r[f"dice_{b}"] = float(d[acuan.bidang.values == b].mean())
        for u in ["kecil", "sedang", "besar"]:
            r[f"dice_tumor_{u}"] = float(d[np.asarray(ukuran) == u].mean())
        bu.append(r)
    bu = pd.DataFrame(bu)
    batas = np.percentile(persen, [100 / 3, 200 / 3])
    # Pareto Dice vs GFLOPs
    opt = []
    for i in range(len(kom)):
        dominan = any((ci.dice_macro[j] >= ci.dice_macro[i]) and (ci.gflops[j] <= ci.gflops[i]) and
                      ((ci.dice_macro[j] > ci.dice_macro[i]) or (ci.gflops[j] < ci.gflops[i])) for j in range(len(kom)) if j != i)
        opt.append(not dominan)
    ci["optimal_pareto"] = ["ya" if o else "" for o in opt]
    pre = os.path.join(a.akar, "ANALISIS_")
    simpan_csv(pre + "kombinasi_ik95.csv", ci); simpan_csv(pre + "selisih_pasangan.csv", sel)
    simpan_csv(pre + "per_encoder_decoder.csv", pk); simpan_csv(pre + "bidang_dan_ukuran_tumor.csv", bu)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200)
        p = ci[ci.optimal_pareto == "ya"].sort_values("gflops")
        ax.plot(p.gflops, p.dice_macro, "k--", lw=1, label="Garis optimal Pareto")
        for _, r in ci.iterrows():
            o = r.optimal_pareto == "ya"
            ax.errorbar(r.gflops, r.dice_macro, yerr=[[r.dice_macro - r.ik95_bawah], [r.ik95_atas - r.dice_macro]], fmt="o",
                        color="black", mfc="black" if o else "white", ms=6, capsize=3, lw=0.8)
            ax.annotate(r.kombinasi.split("_", 1)[1].replace("_", " + "), (r.gflops, r.dice_macro), textcoords="offset points",
                        xytext=(5, 4), fontsize=7)
        ax.set_xlabel("GFLOPs"); ax.set_ylabel("Dice macro average"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(pre + "grafik_pareto_dice_gflops.png"); plt.close(fig)
    except Exception as e:
        print("Grafik tidak dibuat:", e)
    t = [f"ANALISIS seed {a.seeds} | {len(kom)} kombinasi | Dice per citra = rata-rata seed | bootstrap {B} kali per kelas",
         "", ci.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
         f"Rentang Dice antar-encoder: {rentang['encoder']:.4f} | antar-decoder: {rentang['decoder']:.4f}",
         "Urutan decoder pada setiap encoder: " + " | ".join(f"{e}: {u}" for e, u in urutan.items()),
         f"Batas ukuran tumor (persen luas citra): kecil < {batas[0]:.2f} <= sedang < {batas[1]:.2f} <= besar", "",
         f"Pasangan konsisten berbeda: {(sel.kesimpulan == 'konsisten berbeda').sum()} dari {len(sel)}"]
    open(pre + "RINGKASAN.txt", "w").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__":
    main()
