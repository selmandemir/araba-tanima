import numpy as np


def karisiklik(gercek, tahmin, K):
    C = np.zeros((K, K), int)
    np.add.at(C, (gercek, tahmin), 1)
    return C


def prf(C):
    TP = np.diag(C).astype(float)
    FP = C.sum(0) - TP
    FN = C.sum(1) - TP
    p = np.divide(TP, TP + FP, out=np.zeros_like(TP), where=TP + FP > 0)
    r = np.divide(TP, TP + FN, out=np.zeros_like(TP), where=TP + FN > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(TP), where=p + r > 0)
    return TP.astype(int), FP.astype(int), FN.astype(int), p, r, f


def rapor(P, y, S):
    P = np.asarray(P)
    t = P.argmax(1)
    ilk5 = np.argsort(-P, 1)[:, :5]
    Y = np.eye(P.shape[1])[y]
    r = {"ilk5": 100 * float((ilk5 == y[:, None]).any(1).mean()),
         "kareler": float(((P - Y) ** 2).sum(1).mean())}
    gruplar = {"tam": [s["tam_ad"] for s in S], "marka": [s["marka"] for s in S],
               "model": [s["marka"] + " " + s["model"] for s in S], "yil": [s["yil"] for s in S]}
    for ad, g in gruplar.items():
        adlar, no = np.unique(g, return_inverse=True)
        C = karisiklik(no[y], no[t], len(adlar))
        _, _, _, p, rc, f = prf(C)
        r[ad] = {"dogruluk": 100 * float(np.trace(C) / C.sum()), "precision": 100 * float(p.mean()),
                 "recall": 100 * float(rc.mean()), "f1": 100 * float(f.mean()),
                 "hep_en_sik": 100 * float(C.sum(1).max() / C.sum()), "sinif_sayisi": len(adlar)}
    return r
