import os
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

from lojistik import Lojistik, olcumler
from ortak import K_SINIF, SONUC, TOHUM, etiketler, kaydet, oku, ozellikler

LAMLAR = [0.1, 1, 10, 100, 1000, 10000, 100000]
KAT = 5


def ozet(turlar):
    r = {}
    for kume in ("egitim", "dogrulama"):
        for o in ("dogruluk", "kareler"):
            d = [t[kume][o] for t in turlar]
            r[f"{kume}_{o}"] = float(np.mean(d))
            r[f"{kume}_{o}_std"] = float(np.std(d, ddof=1))
    return r


def main():
    _, y = etiketler("train")
    bolme = list(StratifiedKFold(KAT, shuffle=True, random_state=TOHUM).split(y, y))
    for oz in sys.argv[1:] or ("hogrenk", "resnet"):
        X = ozellikler(oz, "train")
        t0 = time.time()
        ara = f"kfold_{oz}_ara.json"
        tarama = oku(ara) if os.path.exists(os.path.join(SONUC, ara)) else []
        for lam in LAMLAR:
            if any(r["lam"] == lam for r in tarama):
                continue
            turlar = []
            for e, d in bolme:
                M = Lojistik(lam).egit(X[e], y[e], K_SINIF)
                turlar.append({"egitim": olcumler(M.olasilik(X[e]), y[e]),
                               "dogrulama": olcumler(M.olasilik(X[d]), y[d])})
            r = {"lam": lam, **ozet(turlar),
                 "katlar": [t["dogrulama"]["dogruluk"] for t in turlar]}
            tarama.append(r)
            kaydet(ara, tarama)
            print(f"{oz:8s} lam={lam:<8g} egitim %{r['egitim_dogruluk']:5.1f}  "
                  f"dogrulama %{r['dogrulama_dogruluk']:5.1f} +- {r['dogrulama_dogruluk_std']:.1f}  "
                  f"kareler {r['egitim_kareler']:.3f} / {r['dogrulama_kareler']:.3f}", flush=True)
        en = min(tarama, key=lambda r: r["dogrulama_kareler"])["lam"]
        egri = []
        for oran in (0.2, 0.4, 0.6, 0.8, 1.0):
            turlar = []
            for e, d in bolme:
                rng = np.random.default_rng(TOHUM)
                s = rng.permutation(e)[: int(oran * len(e))]
                M = Lojistik(en).egit(X[s], y[s], K_SINIF)
                turlar.append({"egitim": olcumler(M.olasilik(X[s]), y[s]),
                               "dogrulama": olcumler(M.olasilik(X[d]), y[d])})
            egri.append({"foto": len(s), **ozet(turlar)})
        cikti = {"secilen_lam": en, "tarama": tarama, "ogrenme_egrisi": egri}
        kaydet(f"kfold_{oz}.json", cikti)
        print(oz, "secilen lambda:", en, f"({time.time() - t0:.0f} sn)", flush=True)


if __name__ == "__main__":
    main()
