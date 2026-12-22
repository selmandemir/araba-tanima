import os

import numpy as np
import torch

from veri import D, YILLAR, Birlesik
from egit import DOSYA, ag_kur, tahmin
from lojistik import olcumler
from olcut import karisiklik, prf
from ortak import kaydet


def puan(gercek, tah, K):
    C = karisiklik(gercek, tah, K)
    v = C.sum(1) > 0
    _, _, _, p, r, f = prf(C)
    return {"dogruluk": 100 * float(np.trace(C) / C.sum()), "precision": 100 * float(p[v].mean()),
            "recall": 100 * float(r[v].mean()), "f1": 100 * float(f[v].mean()),
            "hep_en_sik": 100 * float(C.sum(1).max() / C.sum()), "sinif_sayisi": int(v.sum())}


def main():
    V = Birlesik()
    t = np.flatnonzero(V.test)
    ag = ag_kur(V.K)
    ag.load_state_dict(torch.load(DOSYA, weights_only=True))
    P, Y = tahmin(ag, V, t)
    kar = olcumler(P, V.y[t])["kareler"]
    ilk5 = P.topk(5, 1).indices.cpu().numpy()
    tah = {"resnet": P.argmax(1).cpu().numpy()}
    yil = Y.argmax(1).cpu().numpy()
    lo = os.path.join(D, "tahmin_lojistik.npy")
    if os.path.exists(lo):
        tah["lojistik"] = np.load(lo)
    y, yg, kay = V.y[t], V.yno[t], V.kaynak[t]
    markalar, mno = np.unique([c[0] for c in V.siniflar], return_inverse=True)
    cikti = {"kareler": kar}
    for ad, p in tah.items():
        for g, q in (("hepsi", kay >= 0), ("stanford", kay == 0), ("dvm", kay == 1)):
            r = {"foto": int(q.sum()), "model": puan(y[q], p[q], V.K),
                 "marka": puan(mno[y[q]], mno[p[q]], len(markalar))}
            if ad == "resnet":
                v = q & (yg >= 0)
                fark = np.abs(yil[v] - yg[v])
                r["ilk5"] = 100 * float((ilk5[q] == y[q, None]).any(1).mean())
                r["yil"] = {**puan(yg[v], yil[v], len(YILLAR)), "en_fazla_1": 100 * float((fark <= 1).mean()),
                            "en_fazla_2": 100 * float((fark <= 2).mean())}
            cikti[f"{ad}_{g}"] = r
            print(f"\n{ad} / {g} ({r['foto']} foto)", f"ilk5 %{r['ilk5']:.1f}" if "ilk5" in r else "")
            for h in ("model", "marka", "yil"):
                if h in r:
                    print(f"  {h:6s}", {a: round(b, 1) for a, b in r[h].items()})
    TP, FP, FN, pr, rc, f = prf(karisiklik(y, tah["resnet"], V.K))
    cikti["siniflar"] = [{"marka": c[0], "model": c[1], "TP": int(TP[i]), "FP": int(FP[i]), "FN": int(FN[i]),
                          "precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f[i])}
                         for i, c in enumerate(V.siniflar)]
    kaydet("birlesik_test.json", cikti)
    print("\nkareler hatasi", round(kar, 3))
    for q in cikti["siniflar"]:
        if (q["marka"], q["model"]) in {("Renault", "Clio"), ("Renault", "Megane"), ("Fiat", "Tipo"), ("Dacia", "Duster"),
                                        ("Chevrolet", "Captiva"), ("Opel", "Corsa"), ("Opel", "Astra")}:
            print(q)


if __name__ == "__main__":
    main()
