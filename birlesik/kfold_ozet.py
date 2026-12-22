import os

import numpy as np

from veri import D, Birlesik
from olcut import karisiklik, prf
from ortak import kaydet

V = Birlesik()
_, mno = np.unique([c[0] for c in V.siniflar], return_inverse=True)
T = []
for i, (_, d) in enumerate(V.bolme(), 1):
    yol = os.path.join(D, f"dogrulama{i}.npz")
    if not os.path.exists(yol):
        continue
    z = np.load(yol)
    assert (z["d"] == d).all()
    y, p, g = V.y[d], z["p"], V.yno[d]
    C = karisiklik(y, p, V.K)
    v = C.sum(1) > 0
    _, _, _, pr, rc, f = prf(C)
    yil = np.abs(z["yil"] - g)[g >= 0]
    T.append({"dogruluk": 100 * np.mean(y == p), "marka": 100 * np.mean(mno[y] == mno[p]),
              "precision": 100 * pr[v].mean(), "recall": 100 * rc[v].mean(), "f1": 100 * f[v].mean(),
              "kareler": float(z["kareler"]), "yil": 100 * np.mean(yil == 0), "yil_2": 100 * np.mean(yil <= 2)})
r = {"tur_sayisi": len(T)}
print(len(T), "tur")
for o in T[0]:
    d = [float(t[o]) for t in T]
    r[o] = {"turlar": d, "ortalama": float(np.mean(d)), "std": float(np.std(d, ddof=1)) if len(d) > 1 else None}
    print(f"{o:10s}", " ".join(f"{x:7.3f}" for x in d), f"  ort {r[o]['ortalama']:.3f}  std {r[o]['std'] or 0:.3f}")
kaydet("birlesik_kfold_resnet.json", r)
