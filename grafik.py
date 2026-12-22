import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ortak import SONUC, oku

MAVI, TURUNCU, YESIL = "#257de0", "#f47230", "#00b894"
YAZI, GRI = "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "axes.labelcolor": GRI, "xtick.color": GRI,
                     "ytick.color": GRI, "text.color": YAZI, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#ececec", "legend.frameon": False, "figure.dpi": 160})
ADLAR = {"hogrenk": "HOG + renk", "resnet": "Hazır ResNet özellikleri"}
MODELLER = {"lojistik_hogrenk": "Lojistik regresyon\nHOG + renk",
            "lojistik_resnet": "Lojistik regresyon\nResNet özellikleri", "resnet_tam": "ResNet-50\ntamamı eğitildi"}


def bitir(fig, ad):
    fig.tight_layout()
    fig.savefig(os.path.join(SONUC, ad), facecolor="white")
    plt.close(fig)


def cizgi(ax, x, r, olcu):
    for kume, renk, ad in (("egitim", MAVI, "Eğitim"), ("dogrulama", TURUNCU, "Doğrulama")):
        d = [q[f"{kume}_{olcu}"] for q in r]
        ax.plot(x, d, color=renk, lw=2, marker="o", ms=5, label=ad)
        if kume == "dogrulama":
            s = [q[f"{kume}_{olcu}_std"] for q in r]
            ax.fill_between(x, [a - b for a, b in zip(d, s)], [a + b for a, b in zip(d, s)],
                            color=renk, alpha=.18, lw=0)


def lambda_grafigi(kf, olcu, etiket, dosya):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for a, oz in zip(ax, ADLAR):
        r = kf[oz]["tarama"]
        cizgi(a, [q["lam"] for q in r], r, olcu)
        a.set_xscale("log")
        a.axvline(kf[oz]["secilen_lam"], color=GRI, lw=1, ls="--")
        a.text(kf[oz]["secilen_lam"], 1.0, f" seçilen λ = {kf[oz]['secilen_lam']:g}", color=GRI,
               fontsize=9, transform=a.get_xaxis_transform(), va="bottom", ha="center")
        a.set_title(ADLAR[oz], loc="left", pad=20)
        a.set_xlabel("λ   (sol: karmaşık model, sağ: basit model)")
        a.set_ylim(bottom=0)
    ax[0].set_ylabel(etiket)
    ax[0].legend()
    bitir(fig, dosya)


def main():
    kf = {oz: oku(f"kfold_{oz}.json") for oz in ADLAR}
    lambda_grafigi(kf, "dogruluk", "Doğruluk (%)", "1_lambda_dogruluk.png")
    lambda_grafigi(kf, "kareler", "Ortalama kareler hatası", "2_lambda_kareler.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, oz in zip(ax, ADLAR):
        r = kf[oz]["ogrenme_egrisi"]
        cizgi(a, [q["foto"] for q in r], r, "dogruluk")
        a.set_title(ADLAR[oz], loc="left")
        a.set_xlabel("Eğitimde kullanılan fotoğraf")
        a.set_ylim(0, 105)
    ax[0].set_ylabel("Doğruluk (%)")
    ax[0].legend()
    bitir(fig, "3_ogrenme_egrisi.png")

    r = kf["resnet"]["ogrenme_egrisi"]
    fig, a = plt.subplots(figsize=(7.5, 4.2))
    cizgi(a, [q["foto"] for q in r], r, "kareler")
    a.set_xlabel("Eğitimde kullanılan fotoğraf")
    a.set_ylabel("Ortalama kareler hatası")
    a.set_ylim(0, 1)
    a.legend()
    bitir(fig, "11_ogrenme_egrisi_hata.png")

    if os.path.exists(os.path.join(SONUC, "resnet_egitim.json")):
        e = oku("resnet_egitim.json")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for a, o, ad in zip(ax, ("dogruluk", "kareler"), ("Doğruluk (%)", "Ortalama kareler hatası")):
            x = [q["epoch"] for q in e["epochlar"]]
            for k, renk, et in (("egitim", MAVI, "Eğitim"), ("dogrulama", TURUNCU, "Doğrulama")):
                a.plot(x, [q[k][o] for q in e["epochlar"]], color=renk, lw=2, marker="o", ms=4, label=et)
            a.set_ylabel(ad)
            a.set_xlabel("Epoch")
            a.set_ylim(bottom=0)
        ax[0].legend()
        bitir(fig, "4_resnet_egitim.png")

    t = oku("test.json")
    var = [m for m in MODELLER if m in t]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (m, renk) in enumerate(zip(var, (MAVI, TURUNCU, YESIL))):
        x = [j + (i - (len(var) - 1) / 2) * .27 for j in range(4)]
        d = [t[m][g]["dogruluk"] for g in ("tam", "marka", "model", "yil")]
        ax.bar(x, d, .25, color=renk, label=MODELLER[m].replace("\n", ", "))
        for a, b in zip(x, d):
            ax.text(a, b + 1, f"{b:.1f}".replace(".", ","), ha="center", fontsize=9)
    for j, g in enumerate(("tam", "marka", "model", "yil")):
        b = t[var[0]][g]["hep_en_sik"]
        ax.plot([j - .42, j + .42], [b, b], color=YAZI, lw=1.5, ls="--",
                label="Hep en sık sınıfı söylemek" if j == 0 else None)
    ax.set_xticks(range(4), ["Marka + model + yıl", "Marka", "Model", "Yıl"])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test doğruluğu (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2, fontsize=10)
    bitir(fig, "5_test_karsilastirma.png")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (o, ad, renk) in enumerate((("precision", "Precision", MAVI), ("recall", "Recall", TURUNCU), ("f1", "F1", YESIL))):
        x = [j + (i - 1) * .27 for j in range(len(var))]
        d = [t[m]["tam"][o] for m in var]
        ax.bar(x, d, .25, color=renk, label=ad)
        for a, b in zip(x, d):
            ax.text(a, b + 1, f"{b:.1f}".replace(".", ","), ha="center", fontsize=9)
    ax.set_xticks(range(len(var)), [MODELLER[m] for m in var])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 105)
    ax.set_ylabel("196 sınıfın ortalaması (%)")
    ax.legend(loc="upper left", ncol=3)
    bitir(fig, "6_precision_recall_f1.png")


if __name__ == "__main__":
    main()
