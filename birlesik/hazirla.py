import csv
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adlar import eslestir, marka, sade

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(KOK, "veri_dvm")
EN_AZ = 40


def paketle(a, m):
    x, y = io.BytesIO(), io.BytesIO()
    a.save(x, "JPEG", quality=90)
    m.convert("1").save(y, "PNG")
    return x.getvalue(), y.getvalue()


def yaz(ad, kayitlar):
    yer, etiket, n = [], [], 0
    with open(os.path.join(D, ad + ".bin"), "wb") as f:
        for (j, m), e in kayitlar:
            f.write(j + m)
            yer.append((n, len(j), len(m)))
            etiket.append(e)
            n += len(j) + len(m)
    with open(os.path.join(D, ad + ".json"), "w", encoding="utf-8") as f:
        json.dump({"yer": yer, "etiket": etiket}, f)
    print(ad, len(yer), "fotograf", round(n / 1e6), "MB", flush=True)


def stanford():
    from kes import kes
    from ortak import etiketler, siniflar
    S = siniflar()

    def uret():
        atlanan = 0
        with ThreadPoolExecutor(6) as h:
            for kume in ("train", "test"):
                dosya, y = etiketler(kume)
                yol = [os.path.join(KOK, "veri", kume, d) for d in dosya]

                def ac(p):
                    r = Image.open(p)
                    r.draft("RGB", (640, 480))
                    return r.convert("RGB")
                sonraki = h.submit(lambda: [ac(p) for p in yol[:8]])
                for i in range(0, len(yol), 8):
                    R = sonraki.result()
                    sonraki = h.submit(lambda b: [ac(p) for p in yol[b:b + 8]], i + 8)
                    for j, k in enumerate(kes(R)):
                        if k is None:
                            atlanan += 1
                            continue
                        s = S[y[i + j]]
                        yield paketle(*k), [s["marka"], s["model"], int(s["yil"]), kume, dosya[i + j]]
                    if i % 2000 == 0:
                        print(kume, i, "bulunamayan", atlanan, flush=True)
    yaz("stanford", uret())


def dvm_zip(yol):
    from scipy.ndimage import binary_opening, label
    r = []
    with zipfile.ZipFile(yol) as z:
        for ad in z.namelist():
            if not ad.endswith(".jpg"):
                continue
            j = z.read(ad)
            I = np.asarray(Image.open(io.BytesIO(j)).convert("RGB"))
            if I.shape != (300, 300, 3):
                continue
            L, _ = label((I >= 248).all(2))
            kenar = np.unique(np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]]))
            M = binary_opening(~np.isin(L, kenar[kenar > 0]), iterations=1)
            if M.mean() < 0.1:
                continue
            m = io.BytesIO()
            Image.fromarray(M).save(m, "PNG")
            r.append((ad, j, m.getvalue()))
    return r


def dvm():
    import polars as pl
    t = pl.read_parquet(os.path.join(D, "data.parquet")).with_columns(pl.col("Maker").cast(str))
    bilgi = {a: (m, g, int(y) if y else 0) for m, g, y, a in
             t.select("Maker", "Genmodel", "Reg_year", "Car Picture").rows()}
    z = sorted(os.path.join(D, f) for f in os.listdir(D) if f.endswith(".zip"))

    def uret():
        with ProcessPoolExecutor(8) as h:
            for r in h.map(dvm_zip, z):
                for ad, j, m in r:
                    if ad in bilgi:
                        yield (j, m), [*bilgi[ad], "", ad]
    yaz("dvm", uret())


def birlestir():
    from sklearn.model_selection import train_test_split
    s, d = (json.load(open(os.path.join(D, a + ".json"), encoding="utf-8")) for a in ("stanford", "dvm"))
    n = Counter((marka(e[0]), e[1]) for e in d["etiket"])
    sik = [c for c, k in n.most_common() if k >= EN_AZ]
    es = eslestir(sorted({(e[0], e[1]) for e in s["etiket"]}), [c for c, _ in n.most_common()])

    def ad_s(e):
        g = es[(e[0], e[1])]
        if g is None:
            g = re.sub(r"\b\w", lambda q: q.group().upper(), sade(e[1])) or e[1]
        return marka(e[0]), g
    stan = [ad_s(e) for e in s["etiket"]]
    kabul = set(sik) | set(stan)
    dv = [(marka(e[0]), e[1]) for e in d["etiket"]]
    siniflar = sorted(kabul)
    no = {c: i for i, c in enumerate(siniflar)}
    kay = os.path.getsize(os.path.join(D, "stanford.bin"))
    al = [i for i, c in enumerate(dv) if c in no]
    yer = np.array(s["yer"] + [[d["yer"][i][0] + kay, *d["yer"][i][1:]] for i in al], np.int64)
    y = np.array([no[c] for c in stan] + [no[dv[i]] for i in al])
    yil = np.array([e[2] for e in s["etiket"]] + [d["etiket"][i][2] for i in al])
    kaynak = np.array([0] * len(stan) + [1] * len(al))
    test = np.array([e[3] == "test" for e in s["etiket"]] + [False] * len(al))
    dn = np.flatnonzero(kaynak == 1)
    cok = np.bincount(y[dn], minlength=len(no))[y[dn]] >= 5
    _, t = train_test_split(dn[cok], test_size=0.2, random_state=0, stratify=y[dn[cok]])
    test[t] = True
    np.savez(os.path.join(D, "birlesik.npz"), yer=yer, y=y, yil=yil, kaynak=kaynak, test=test,
             siniflar=np.array(siniflar))
    with open(os.path.join(D, "birlesik.bin"), "wb") as f:
        for a in ("stanford", "dvm"):
            with open(os.path.join(D, a + ".bin"), "rb") as g:
                while b := g.read(1 << 24):
                    f.write(b)
    with open(os.path.join(KOK, "birlesik", "siniflar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "marka", "model", "stanford_egitim", "dvm_egitim", "test"])
        for i, c in enumerate(siniflar):
            q = y == i
            w.writerow([i, *c, int((q & ~test & (kaynak == 0)).sum()), int((q & ~test & (kaynak == 1)).sum()),
                        int((q & test).sum())])
    e = np.bincount(y[~test], minlength=len(no))
    print("sinif", len(no), "marka", len({c[0] for c in siniflar}), "egitim", (~test).sum(), "test", test.sum(),
          "| sinif basina egitim: en az", e.min(), "ortanca", np.median(e), "en cok", e.max(),
          "| iki sette de olan", len(set(stan) & set(dv)))


if __name__ == "__main__":
    {"stanford": stanford, "dvm": dvm, "birlestir": birlestir}[sys.argv[1]]()
