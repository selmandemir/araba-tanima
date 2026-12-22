import csv
import json
import os

import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
ONBELLEK = os.path.join(KOK, "onbellek")
SONUC = os.path.join(KOK, "sonuclar")
MODEL = os.path.join(KOK, "modeller")
H, W = 240, 320
K_SINIF = 196
TOHUM = 0

for k in (ONBELLEK, SONUC, MODEL):
    os.makedirs(k, exist_ok=True)


def etiketler(kume):
    with open(os.path.join(KOK, "veri", kume + ".csv")) as f:
        s = list(csv.DictReader(f))
    return [r["dosya"] for r in s], np.array([int(r["sinif"]) - 1 for r in s])


def siniflar():
    with open(os.path.join(KOK, "veri", "siniflar.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def goruntuler(kume):
    return np.load(os.path.join(ONBELLEK, f"foto_{kume}.npy"), mmap_mode="r")


def ozellikler(ad, kume):
    return np.load(os.path.join(ONBELLEK, f"{ad}_{kume}.npy"))


def kaydet(ad, veri):
    with open(os.path.join(SONUC, ad), "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=1)


def oku(ad):
    with open(os.path.join(SONUC, ad), encoding="utf-8") as f:
        return json.load(f)
