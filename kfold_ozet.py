import os

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from lojistik import Lojistik
from olcut import rapor
from ortak import K_SINIF, ONBELLEK, TOHUM, etiketler, goruntuler, kaydet, oku, ozellikler, siniflar
from resnet_egit import DOSYA, ag_kur, tahmin


def main():
    S = siniflar()
    _, y = etiketler("train")
    bolme = list(StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(y, y))
    turlar = {}
    for oz in ("hogrenk", "resnet"):
        X = ozellikler(oz, "train")
        lam = oku(f"kfold_{oz}.json")["secilen_lam"]
        turlar["lojistik_" + oz] = [
            rapor(Lojistik(lam).egit(X[e], y[e], K_SINIF).olasilik(X[d]).cpu().numpy(), y[d], S)
            for e, d in bolme]
    yol = os.path.join(ONBELLEK, "resnet_tur{}.npy")
    if not os.path.exists(yol.format(1)):
        ag = ag_kur()
        ag.load_state_dict(torch.load(DOSYA, weights_only=True))
        np.save(yol.format(1), tahmin(ag, goruntuler("train"), bolme[0][1]).cpu().numpy())
    turlar["resnet_tam"] = [rapor(np.load(yol.format(i + 1)), y[d], S)
                            for i, (_, d) in enumerate(bolme) if os.path.exists(yol.format(i + 1))]
    cikti = {}
    for ad, r in turlar.items():
        satir = {"tur_sayisi": len(r)}
        for o in ("dogruluk", "precision", "recall", "f1", "kareler"):
            d = [q["kareler"] if o == "kareler" else q["tam"][o] for q in r]
            satir[o] = {"turlar": d, "ortalama": float(np.mean(d)),
                        "std": float(np.std(d, ddof=1)) if len(d) > 1 else None}
        for g in ("marka", "model", "yil"):
            satir[g] = float(np.mean([q[g]["dogruluk"] for q in r]))
        cikti[ad] = satir
        print(ad, len(r), "tur")
        for o in ("dogruluk", "precision", "recall", "f1", "kareler"):
            q = satir[o]
            print(f"  {o:10s}", " ".join(f"{v:7.3f}" for v in q["turlar"]), f"  ort {q['ortalama']:.3f}  std {q['std'] or 0:.3f}")
        print("  marka/model/yil", *(round(satir[g], 1) for g in ("marka", "model", "yil")))
    kaydet("kfold_ozet.json", cikti)


if __name__ == "__main__":
    main()
