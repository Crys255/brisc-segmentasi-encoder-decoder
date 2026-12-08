"""Menjalankan 9 kombinasi secara berurutan, terpisah dalam dua tahap sesuai Bab III.
  python jalankan_semua.py --tahap latih --seed 42        pelatihan 9 kombinasi seed 42 (lalu 43, 44)
  python jalankan_semua.py --tahap uji                     pengujian + kompleksitas komputasi + rekap + analisis,
                                                          SETELAH 27 pelatihan (seed 42, 43, 44) selesai
  python jalankan_semua.py --smoke --seed 42               uji coba singkat: latih, putus paksa, lanjut, lalu uji
Run yang sudah selesai dilewati; run setengah jalan dilanjutkan dari checkpoint."""
import argparse, os, subprocess, sys, threading, time, shutil
import pandas as pd
from umum import daftar_run, baca_json, SEED_PENELITIAN

SINI = os.path.dirname(os.path.abspath(__file__))
DIAM_MAKS_MENIT = 45          # bila log tidak bergerak selama ini, proses dianggap macet lalu diulang


def baca_config():
    c = {}
    for ln in open(os.path.join(SINI, "config.env")):
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = ln.split("=", 1); c[k.strip()] = v.strip()
    return c


def tulis(path, s):
    with open(path, "a") as f:
        f.write(s + "\n")


def jalankan(cmd, log_terminal):
    """Jalankan perintah, teruskan keluarannya ke layar dan berkas, hentikan bila macet."""
    env = os.environ.copy()
    env.setdefault("MALLOC_MMAP_THRESHOLD_", "65536")   # RAM dikembalikan ke sistem, mencegah proses mati kehabisan RAM saat melanjutkan
    env.setdefault("MALLOC_TRIM_THRESHOLD_", "0")
    env.setdefault("PYTHONUNBUFFERED", "1")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=SINI, env=env)
    akhir = [time.time()]

    def baca():
        with open(log_terminal, "a") as f:
            for ln in p.stdout:
                sys.stdout.write(ln); sys.stdout.flush(); f.write(ln); f.flush(); akhir[0] = time.time()
    t = threading.Thread(target=baca, daemon=True); t.start()
    while p.poll() is None:
        time.sleep(10)
        if time.time() - akhir[0] > DIAM_MAKS_MENIT * 60:
            print(f"!!! Tidak ada keluaran selama {DIAM_MAKS_MENIT} menit, proses dihentikan dan diulang", flush=True)
            p.kill(); p.wait(); t.join(5); return 99
    t.join(30)
    return p.returncode


def salin_rclone(tujuan, sumber, sub):
    if not tujuan or not shutil.which("rclone"):
        return
    r = subprocess.run(["rclone", "copy", sumber, f"{tujuan}/{sub}", "--exclude", "terakhir*.pt", "--exclude", "*.tmp*"],
                       capture_output=True, text=True)
    print(f"   cadangan Drive {tujuan}/{sub}: {'OK' if r.returncode == 0 else 'GAGAL ' + r.stderr[-300:]}", flush=True)


def coba_berulang(nama, langkah, logt, penanda, percobaan):
    for coba in range(1, percobaan + 1):
        print(f"\n######## {nama} | percobaan {coba} | {time.strftime('%H:%M:%S')}", flush=True)
        out = langkah[0][langkah[0].index("--keluar") + 1]
        if os.path.exists(os.path.join(out, "GAGAL.txt")):
            os.replace(os.path.join(out, "GAGAL.txt"), os.path.join(out, f"GAGAL_percobaan{coba-1}.txt"))
        rc = 0
        for cmd in langkah:
            rc = jalankan(cmd, logt)
            if rc != 0:
                break
        if rc == 0 and os.path.exists(os.path.join(out, penanda)):
            return True
        print(f"!!! {nama} gagal (kode {rc}), dicoba lagi dalam 30 detik (lanjut dari checkpoint)", flush=True); time.sleep(30)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tahap", choices=["latih", "uji"], default="latih")
    ap.add_argument("--seed", type=int, help="seed untuk tahap latih / smoke (42, 43, atau 44)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEED_PENELITIAN), help="seed yang diuji pada tahap uji")
    ap.add_argument("--sebagian", action="store_true", help="tahap uji walau belum semua seed selesai dilatih (hanya untuk pengecekan)")
    ap.add_argument("--ulang", action="store_true", help="hapus hasil uji lama (mis. dari --sebagian) lalu uji ulang semuanya")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--percobaan", type=int, default=3)
    a = ap.parse_args()
    c = baca_config(); WORK = c["WORK"]; py = sys.executable
    cache = os.path.join(WORK, "cache", "brisc224.npz")
    if not os.path.exists(cache):
        print(f"!!! Cache data {cache} belum ada. Jalankan dulu: bash 01_ambil_data.sh"); return 2
    akar_hasil = os.path.join(WORK, "hasil_smoke" if a.smoke else "hasil")
    RUN = daftar_run(); ok, gagal = [], []

    if a.smoke or a.tahap == "latih":
        if a.seed not in SEED_PENELITIAN:
            print(f"!!! Seed {a.seed} bukan seed penelitian {SEED_PENELITIAN}. Pakai 42, 43, atau 44."); return 2
        akar = os.path.join(akar_hasil, f"seed{a.seed}"); os.makedirs(akar, exist_ok=True)
        status = os.path.join(akar, "STATUS.txt"); logt = os.path.join(akar, "log_terminal.txt")
        tulis(status, f"===== mulai {time.strftime('%Y-%m-%d %H:%M:%S')} | seed {a.seed} | {'UJI COBA (latih + uji)' if a.smoke else 'TAHAP LATIH'} =====")
        for nama, enc, arch in RUN:
            out = os.path.join(akar, nama); penanda = "SELESAI.json" if a.smoke else "selesai_latih.json"
            if os.path.exists(os.path.join(out, penanda)):
                print(f"== {nama}: sudah selesai, dilewati", flush=True); ok.append(nama); continue
            dasar = [py, "-u", "latih.py", "--encoder", enc, "--arch", arch, "--seed", str(a.seed), "--cache", cache, "--keluar", out]
            if a.smoke:
                langkah = [dasar + ["--smoke", "--tahap", "latih", "--epochs", "2", "--uji-putus", "1"],
                           dasar + ["--smoke", "--tahap", "latih", "--epochs", "2"], dasar + ["--smoke", "--tahap", "uji"]]
            else:
                langkah = [dasar + ["--tahap", "latih"]]
            berhasil = coba_berulang(nama, langkah, logt, penanda, a.percobaan)
            if a.smoke and berhasil:                      # pastikan melanjutkan dari checkpoint benar-benar terjadi
                r = pd.read_csv(os.path.join(out, "riwayat_epoch.csv")); lg = open(os.path.join(out, "log.txt")).read()
                if list(r.epoch) != [1, 2] or "MELANJUTKAN" not in lg or "UJI PUTUS" not in lg:
                    berhasil = False; print(f"!!! {nama}: uji putus lalu lanjut TIDAK sesuai", flush=True)
            l = baca_json(os.path.join(out, "selesai_latih.json"), {})
            if berhasil:
                ok.append(nama)
                tulis(status, f"{time.strftime('%Y-%m-%d %H:%M:%S')} OK    {nama} | epoch terbaik {l.get('epoch_terbaik')} dari {l.get('epoch_dijalankan')}"
                              f" | Dice validasi {l.get('dice_val_terbaik', 0):.4f} | {l.get('waktu_latih_menit')} menit")
                if not a.smoke:
                    salin_rclone(c.get("RCLONE_TUJUAN", ""), out, f"seed{a.seed}/{nama}")
            else:
                gagal.append(nama); tulis(status, f"{time.strftime('%Y-%m-%d %H:%M:%S')} GAGAL {nama} | lihat {out}/log.txt dan GAGAL.txt")
        pesan = f"{len(ok)} dari {len(RUN)} run OK" + (". SEMUA AMAN" if not gagal else f". GAGAL: {', '.join(gagal)}")
        if a.smoke:
            subprocess.run([py, "rekap.py", akar_hasil], cwd=SINI)
            subprocess.run([py, "analisis.py", akar_hasil, "--seeds", str(a.seed)], cwd=SINI)
            if not gagal:
                est = [(n, float(pd.read_csv(os.path.join(akar, n, "riwayat_epoch.csv")).detik.iloc[-1]) / 66 * 3235) for n, _, _ in RUN]
                pesan += "\nPerkiraan kasar detik per epoch penuh: " + ", ".join(f"{n.split('_', 1)[1]} {e:.0f}" for n, e in est)
                pesan += f"\nPerkiraan kasar total bila semua sampai 100 epoch: {sum(e for _, e in est) * 100 / 3600:.1f} jam (biasanya lebih cepat karena early stopping)"
        else:
            belum = [s for s in SEED_PENELITIAN if not all(os.path.exists(os.path.join(akar_hasil, f"seed{s}", n, "selesai_latih.json")) for n, _, _ in RUN)]
            pesan += (f"\nSeed yang belum selesai dilatih: {belum}. Tahap uji dijalankan setelah semuanya selesai." if belum
                      else "\nSELURUH 27 PELATIHAN SELESAI. Berikutnya: bash 06_uji.sh")
            salin_rclone(c.get("RCLONE_TUJUAN", ""), akar, f"seed{a.seed}")
        print("\n" + pesan, flush=True); tulis(status, pesan)
        return 0 if not gagal else 1

    # ===================== tahap uji (setelah seluruh pelatihan) =====================
    belum = [(s, n) for s in a.seeds for n, _, _ in RUN if not os.path.exists(os.path.join(akar_hasil, f"seed{s}", n, "selesai_latih.json"))]
    if belum and not a.sebagian:
        print(f"!!! Tahap uji ditolak: {len(belum)} pelatihan belum selesai, contoh {belum[:3]}.")
        print("    Sesuai Bab III, data uji baru dipakai setelah seluruh pelatihan selesai.")
        print("    (Untuk pengecekan saja: bash 06_uji.sh --sebagian)"); return 2
    if a.ulang:
        for s in a.seeds:
            for nama, _, _ in RUN:
                for f in ("SELESAI.json", "uji_per_citra.csv", "uji_ringkasan.json", "prediksi_uji.npz", "kompleksitas_komputasi.json"):
                    p = os.path.join(akar_hasil, f"seed{s}", nama, f)
                    if os.path.exists(p):
                        os.remove(p)
        print("Hasil uji lama dihapus, semua diuji ulang.", flush=True)
    status = os.path.join(akar_hasil, "STATUS_UJI.txt"); logt = os.path.join(akar_hasil, "log_terminal_uji.txt")
    tulis(status, f"===== mulai {time.strftime('%Y-%m-%d %H:%M:%S')} | TAHAP UJI | seed {a.seeds}{' | SEBAGIAN' if belum else ''} =====")
    for s in a.seeds:
        for nama, enc, arch in RUN:
            out = os.path.join(akar_hasil, f"seed{s}", nama); tag = f"seed{s}/{nama}"
            if not os.path.exists(os.path.join(out, "selesai_latih.json")):
                continue
            if os.path.exists(os.path.join(out, "SELESAI.json")):
                print(f"== {tag}: sudah diuji, dilewati", flush=True); ok.append(tag); continue
            cmd = [py, "-u", "latih.py", "--tahap", "uji", "--encoder", enc, "--arch", arch, "--seed", str(s), "--cache", cache, "--keluar", out]
            if coba_berulang(tag, [cmd], logt, "SELESAI.json", a.percobaan):
                ok.append(tag); r = baca_json(os.path.join(out, "SELESAI.json"))
                tulis(status, f"{time.strftime('%Y-%m-%d %H:%M:%S')} OK    {tag} | Dice macro {r['dice_macro']:.4f} | HD95 {r['hd95_macro']:.2f} | {r['gflops']} GFLOPs")
            else:
                gagal.append(tag); tulis(status, f"{time.strftime('%Y-%m-%d %H:%M:%S')} GAGAL {tag}")
    subprocess.run([py, "rekap.py", akar_hasil], cwd=SINI)
    lengkap = [s for s in a.seeds if all(os.path.exists(os.path.join(akar_hasil, f"seed{s}", n, "SELESAI.json")) for n, _, _ in RUN)]
    if lengkap:
        subprocess.run([py, "analisis.py", akar_hasil, "--seeds"] + [str(s) for s in lengkap], cwd=SINI)
    salin_rclone(c.get("RCLONE_TUJUAN", ""), akar_hasil, "hasil_tanpa_bobot")
    pesan = f"TAHAP UJI: {len(ok)} run diuji" + (". SEMUA AMAN" if not gagal else f". GAGAL: {', '.join(gagal)}")
    print("\n" + pesan, flush=True); tulis(status, pesan)
    return 0 if not gagal else 1


if __name__ == "__main__":
    sys.exit(main())
