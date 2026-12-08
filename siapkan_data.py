"""Periksa dataset BRISC dan buat cache 224 x 224 sesuai praproses Bab III.
Citra: abu-abu, diubah ukuran bilinear ke 224 x 224 (uint8). Mask: tetangga terdekat ke 224 x 224, lalu ambang > 127.
Pemakaian: python siapkan_data.py <folder_segmentation_task> <berkas_cache.npz>"""
import os, sys, time
import numpy as np, pandas as pd
from PIL import Image
from umum import SETTING, md5_berkas

def U(kolom):
    return np.asarray([str(v) for v in kolom], dtype='U64')


SINI = os.path.dirname(os.path.abspath(__file__))


def main(seg, out):
    csv = os.path.join(SINI, "pembagian_data.csv")
    df = pd.read_csv(csv)
    assert len(df) == 4659, f"pembagian_data.csv harus 4659 baris, ternyata {len(df)}"
    jml = df.split.value_counts().to_dict()
    assert jml == {"train": 3235, "val": 571, "test": 853}, f"jumlah split salah: {jml}"
    S = SETTING["ukuran"]
    N = len(df)
    img = np.zeros((N, S, S), np.uint8); msk = np.zeros((N, S, S), np.uint8)
    hilang = []
    t0 = time.time()
    for i, r in enumerate(df.itertuples()):
        folder = "test" if r.split == "test" else "train"
        pi = os.path.join(seg, folder, "images", r.file + ".jpg")
        pm = os.path.join(seg, folder, "masks", r.file + ".png")
        if not (os.path.isfile(pi) and os.path.isfile(pm)):
            hilang.append(r.file); continue
        a = Image.open(pi).convert("L").resize((S, S), Image.BILINEAR)
        m = Image.open(pm).convert("L").resize((S, S), Image.NEAREST)
        img[i] = np.asarray(a, np.uint8)
        msk[i] = (np.asarray(m) > 127).astype(np.uint8)
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{N} citra ({time.time()-t0:.0f} detik)", flush=True)
    if hilang:
        print(f"!!! {len(hilang)} berkas tidak ditemukan, contoh: {hilang[:5]}"); sys.exit(1)
    kosong = df.file[msk.reshape(N, -1).sum(1) == 0].tolist()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, img=img, msk=msk, berkas=U(df.file), split=U(df.split), kelas=U(df.kelas), bidang=U(df.bidang),
                        csv_md5=np.array(md5_berkas(csv)))
    os.replace(tmp, out)
    print(f"Cache dibuat: {out} ({os.path.getsize(out)/1e6:.0f} MB)")
    print("Pembagian data:", jml)
    print(f"Mask kosong setelah ambang (seharusnya 0): {len(kosong)} {kosong[:5]}")
    print("DATA SIAP")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    main(sys.argv[1], sys.argv[2])
