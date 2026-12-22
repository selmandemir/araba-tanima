import os

import numpy as np

from veri import KOK, Birlesik
import importlib.util

from adlar import eslestir, marka, sade
from ortak import SONUC, etiketler, kaydet, oku, siniflar

b = importlib.util.spec_from_file_location("ana_grafik", os.path.join(KOK, "grafik.py"))
g = importlib.util.module_from_spec(b)
b.loader.exec_module(g)
plt = g.plt


def eski_model():
    S = siniflar()
    V = Birlesik()
    dvm = [c for c in V.siniflar]
    es = eslestir([(s["marka"], s["model"]) for s in S], dvm)
    ad = [(marka(s["marka"]), (es[(s["marka"], s["model"])] or sade(s["model"])).lower()) for s in S]
    z = np.load(os.path.join(SONUC, "test_tahmin.npz"))
    y, t = z["gercek"], z["resnet_tam"]
    return {"model": 100 * float(np.mean([ad[a] == ad[c] for a, c in zip(y, t)])),
            "marka": 100 * float(np.mean([ad[a][0] == ad[c][0] for a, c in zip(y, t)])),
            "sinif": len(set(ad))}


k, e, t = oku("birlesik_kfold.json"), oku("birlesik_egitim1.json")["epochlar"], oku("birlesik_test.json")
r = eski_model()
print("eski model, Stanford testi:", r, "| yeni:", t["resnet_stanford"]["model"]["dogruluk"], t["resnet_stanford"]["marka"]["dogruluk"])
kaydet("birlesik_eski_karsilastirma.json", r)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a, o, ad in zip(ax, ("dogruluk", "kareler"), ("Doğruluk (%)", "Ortalama kareler hatası")):
    g.cizgi(a, [q["lam"] for q in k["tarama"]], k["tarama"], o)
    a.set_xscale("log")
    a.axvline(k["secilen_lam"], color=g.GRI, lw=1, ls="--")
    a.text(k["secilen_lam"], 1.01, f"seçilen λ = {k['secilen_lam']}", color=g.GRI, fontsize=9,
           transform=a.get_xaxis_transform(), ha="center")
    a.set(xlabel="λ   (sol: karmaşık model, sağ: basit model)", ylabel=ad, ylim=(0, None))
ax[0].legend()
g.bitir(fig, "8_birlesik_lambda.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, o, ad in zip(ax, ("dogruluk", "kareler"), ("Doğruluk (%)", "Ortalama kareler hatası")):
    for q, renk, et in (("egitim", g.MAVI, "Eğitim"), ("dogrulama", g.TURUNCU, "Doğrulama")):
        a.plot([x["epoch"] for x in e], [x[q][o] for x in e], color=renk, lw=2, marker="o", ms=4, label=et)
    a.set(xlabel="Epoch", ylabel=ad, ylim=(0, None))
ax[0].legend()
g.bitir(fig, "9_birlesik_resnet_egitim.png")

fig, ax = plt.subplots(figsize=(9, 4.4))
for i, (m, ad, renk) in enumerate((("lojistik", "Lojistik regresyon", g.MAVI), ("resnet", "ResNet-50, tamamı eğitildi", g.TURUNCU))):
    d = [t[m + "_hepsi"]["marka"]["dogruluk"]] + [t[m + "_hepsi"]["model"][o] for o in ("dogruluk", "precision", "recall", "f1")]
    x = [j + (i - .5) * .36 for j in range(5)]
    ax.bar(x, d, .34, color=renk, label=ad)
    for a, c in zip(x, d):
        ax.text(a, c + 1, f"{c:.1f}".replace(".", ","), ha="center", fontsize=9)
ax.set_xticks(range(5), ["Marka\ndoğruluğu", "Marka + model\ndoğruluğu", "Precision", "Recall", "F1"])
ax.grid(axis="x", visible=False)
ax.set(ylim=(0, 118), ylabel="Test (%)", yticks=range(0, 101, 20))
ax.legend(loc="upper left", ncol=2)
g.bitir(fig, "10_birlesik_test.png")
