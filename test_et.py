import os

import numpy as np
import torch

from lojistik import Lojistik
from olcut import karisiklik, prf, rapor
from ortak import K_SINIF, MODEL, SONUC, etiketler, goruntuler, kaydet, oku, ozellikler, siniflar


def main():
    S = siniflar()
    _, ytr = etiketler("train")
    _, yte = etiketler("test")
    olas = {}
    for oz in ("hogrenk", "resnet"):
        lam = oku(f"kfold_{oz}.json")["secilen_lam"]
        M = Lojistik(lam).egit(ozellikler(oz, "train"), ytr, K_SINIF)
        olas["lojistik_" + oz] = M.olasilik(ozellikler(oz, "test")).cpu().numpy()
    from resnet_egit import DOSYA, ag_kur, tahmin
    if os.path.exists(DOSYA):
        ag = ag_kur()
        ag.load_state_dict(torch.load(DOSYA, weights_only=True))
        olas["resnet_tam"] = tahmin(ag, goruntuler("test")).cpu().numpy()

    cikti = {}
    for ad, P in olas.items():
        r = rapor(P, yte, S)
        t = P.argmax(1)
        TP, FP, FN, p, rc, f = prf(karisiklik(yte, t, K_SINIF))
        r["siniflar"] = [{"ad": S[k]["tam_ad"], "TP": int(TP[k]), "FP": int(FP[k]), "FN": int(FN[k]),
                          "precision": float(p[k]), "recall": float(rc[k]), "f1": float(f[k])}
                         for k in range(K_SINIF)]
        C = karisiklik(yte, t, K_SINIF)
        np.fill_diagonal(C, 0)
        r["karisanlar"] = [{"gercek": S[i // K_SINIF]["tam_ad"], "tahmin": S[i % K_SINIF]["tam_ad"],
                            "adet": int(C.flat[i])} for i in np.argsort(-C.ravel())[:10]]
        cikti[ad] = r
        print(f"\n{ad}: ilk5 %{r['ilk5']:.1f}, kareler hatasi {r['kareler']:.3f}")
        for g in ("tam", "marka", "model", "yil"):
            q = r[g]
            print(f"  {g:6s} dogruluk %{q['dogruluk']:.1f}  precision %{q['precision']:.1f}  "
                  f"recall %{q['recall']:.1f}  F1 %{q['f1']:.1f}  (hep en sik: %{q['hep_en_sik']:.1f})")
        from sklearn.metrics import precision_recall_fscore_support
        sk = precision_recall_fscore_support(yte, t, labels=range(K_SINIF), average="macro", zero_division=0)
        assert np.allclose([p.mean(), rc.mean(), f.mean()], sk[:3])
    kaydet("test.json", cikti)
    np.savez_compressed(os.path.join(SONUC, "test_tahmin.npz"), gercek=yte,
                        **{a: P.argmax(1) for a, P in olas.items()})


if __name__ == "__main__":
    main()
