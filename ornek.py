import os
import sys

import numpy as np
import torch
from PIL import Image

from grafik import GRI, MAVI, TURUNCU, bitir, plt
from ortak import KOK, SONUC, etiketler, goruntuler, siniflar
from resnet_egit import DOSYA, ag_kur, tahmin

S = siniflar()
dosya, y = etiketler("test")
t = np.load(os.path.join(SONUC, "test_tahmin.npz"))["resnet_tam"]
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
sec = [rng.choice(np.flatnonzero(t == y)), rng.choice(np.flatnonzero(t != y))]
ag = ag_kur()
ag.load_state_dict(torch.load(DOSYA, weights_only=True))
fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), width_ratios=[1, 1.1])
for (a, b), i, durum in zip(ax, sec, ("Doğru tahmin", "Yanlış tahmin")):
    P = tahmin(ag, goruntuler("test"), np.array([i]))[0].cpu().numpy()
    a.imshow(Image.open(os.path.join(KOK, "veri", "test", dosya[i])).convert("RGB"))
    a.axis("off")
    a.set_title(f"{durum}\nGerçek: {S[y[i]]['tam_ad']}", loc="left", fontsize=11)
    ilk = np.argsort(-P)[:5]
    b.barh(range(5), 100 * P[ilk], .5, color=[MAVI if k == y[i] else TURUNCU for k in ilk])
    for j, k in enumerate(ilk):
        b.text(0, j - .38, S[k]["tam_ad"] + ("  (gerçek)" if k == y[i] else ""), fontsize=10)
        b.text(100 * P[k] + 1, j, f"%{100 * P[k]:.1f}".replace(".", ","), va="center", fontsize=10)
    b.set(xlim=(0, 112), ylim=(4.5, -.7), yticks=[], xlabel="Olasılık (%)")
    b.grid(axis="y", visible=False)
    print(durum, dosya[i], S[y[i]]["tam_ad"], "->", [(S[k]["tam_ad"], round(100 * float(P[k]), 1)) for k in ilk])
bitir(fig, "7_ornek_tahmin.png")
