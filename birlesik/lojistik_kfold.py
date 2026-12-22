import os

import numpy as np
import torch

from veri import D, Birlesik, olcum_girisi
from kfold import ozet
from lojistik import Lojistik, olcumler
from ortak import kaydet


def ozellik(V):
    yol = os.path.join(D, "ozellik.npy")
    if os.path.exists(yol):
        return np.load(yol)
    from torchvision.models import ResNet50_Weights, resnet50
    ag = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    ag.fc = torch.nn.Identity()
    ag = ag.eval().cuda()
    F = []
    with torch.inference_mode(), torch.autocast("cuda"):
        for _, x in V.parcalar(np.arange(len(V.y)), 128):
            F.append(ag(olcum_girisi(x)).float().cpu().numpy())
    np.save(yol, np.concatenate(F))
    return np.load(yol)


def main():
    V = Birlesik()
    X = ozellik(V)
    print("ozellik", X.shape, flush=True)
    bolme = V.bolme()
    tarama = []
    for lam in (1, 10, 100, 1000, 10000, 100000):
        turlar = []
        for e, d in bolme:
            M = Lojistik(lam, 200).egit(X[e], V.y[e], V.K)
            turlar.append({"egitim": olcumler(M.olasilik(X[e]), V.y[e]),
                           "dogrulama": olcumler(M.olasilik(X[d]), V.y[d])})
            torch.cuda.empty_cache()
        r = {"lam": lam, **ozet(turlar), "katlar": [t["dogrulama"]["dogruluk"] for t in turlar]}
        tarama.append(r)
        print(f"lam={lam:<7g} egitim %{r['egitim_dogruluk']:.1f} dogrulama %{r['dogrulama_dogruluk']:.1f} "
              f"+- {r['dogrulama_dogruluk_std']:.1f} kareler {r['egitim_kareler']:.3f} / {r['dogrulama_kareler']:.3f}", flush=True)
        en = min(tarama, key=lambda q: q["dogrulama_kareler"])["lam"]
        kaydet("birlesik_kfold.json", {"secilen_lam": en, "tarama": tarama})
    e, t = np.flatnonzero(~V.test), np.flatnonzero(V.test)
    P = Lojistik(en, 200).egit(X[e], V.y[e], V.K).olasilik(X[t]).argmax(1).cpu().numpy()
    np.save(os.path.join(D, "tahmin_lojistik.npy"), P)
    print("secilen", en, flush=True)


if __name__ == "__main__":
    main()
