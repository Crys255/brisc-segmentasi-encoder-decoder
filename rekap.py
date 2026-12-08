"""Rekap semua run yang sudah selesai: python rekap.py <WORK>/hasil
Menulis REKAP_semua_run.csv (satu baris per kombinasi per seed), REKAP_rata2_seed.csv (rata-rata, simpangan baku,
minimum, maksimum antar seed), REKAP_per_encoder_decoder.csv, dan REKAP.txt."""
import os, sys, glob
import pandas as pd, numpy as np
from umum import baca_json, KELAS, simpan_csv


def main(akar):
    rows = []
    for f in sorted(glob.glob(os.path.join(akar, "seed*", "*", "SELESAI.json"))):
        d = os.path.dirname(f); u = baca_json(os.path.join(d, "uji_ringkasan.json")); k = baca_json(os.path.join(d, "kompleksitas_komputasi.json"))
        l = baca_json(os.path.join(d, "selesai_latih.json"))
        r = dict(run=os.path.basename(d), seed=l["seed"], encoder=l["encoder"], decoder=l["arch"], epoch_dijalankan=l["epoch_dijalankan"],
                 epoch_terbaik=l["epoch_terbaik"], dice_val=l["dice_val_terbaik"], menit_latih=l["waktu_latih_menit"])
        for m in ("dice", "iou", "hd95"):
            r[f"{m}_macro"] = u["macro"][m]; r[f"{m}_weighted"] = u["weighted"][m]
            for kk in KELAS:
                r[f"{m}_{kk}"] = u["per_kelas"][kk][m]
        r.update(citra_tanpa_prediksi=u["citra_tanpa_prediksi"], parameter_juta=k["parameter_juta"], gflops=k["gflops_fvcore"],
                 ms_per_citra=k["waktu_inferensi_ms_rata2"], citra_per_detik=k["throughput_citra_per_detik"], gpu=k["perangkat"])
        rows.append(r)
    if not rows:
        print("Belum ada run yang selesai."); return
    df = pd.DataFrame(rows).sort_values(["run", "seed"])
    simpan_csv(os.path.join(akar, "REKAP_semua_run.csv"), df)
    num = [c for c in df.columns if c not in ("run", "seed", "encoder", "decoder", "gpu")]
    g = df.groupby(["run", "encoder", "decoder"])[num]
    agg = pd.concat({"rata2": g.mean(), "std": g.std(ddof=1), "min": g.min(), "maks": g.max()}, axis=1)
    agg.columns = [f"{b}_{a}" for a, b in agg.columns]; agg.insert(0, "jumlah_seed", g.size()); agg = agg.reset_index()
    simpan_csv(os.path.join(akar, "REKAP_rata2_seed.csv"), agg)
    pe = pd.concat([df.groupby("encoder")[["dice_macro", "iou_macro", "hd95_macro", "gflops"]].mean().assign(kelompok="encoder"),
                    df.groupby("decoder")[["dice_macro", "iou_macro", "hd95_macro", "gflops"]].mean().assign(kelompok="decoder")])
    simpan_csv(os.path.join(akar, "REKAP_per_encoder_decoder.csv"), pe.reset_index().rename(columns={"index": "komponen"}))
    tampil = df[["run", "seed", "epoch_terbaik", "dice_macro", "iou_macro", "hd95_macro", "dice_glioma", "dice_meningioma",
                 "dice_pituitari", "parameter_juta", "gflops", "ms_per_citra", "citra_per_detik"]]
    teks = tampil.to_string(index=False, float_format=lambda v: f"{v:.4f}")
    open(os.path.join(akar, "REKAP.txt"), "w").write(teks + "\n")
    print(teks)


if __name__ == "__main__":
    main(sys.argv[1])
