import csv
import glob
import json
import os
import sys

import polars as pl

IKI_KELIME = ["AM General", "Aston Martin", "Land Rover"]


def ayir(ad):
    kelimeler = ad.split()
    yil = kelimeler[-1]
    govde = " ".join(kelimeler[:-1])
    marka = kelimeler[0]
    for m in IKI_KELIME:
        if govde.startswith(m + " "):
            marka = m
    model = govde[len(marka):].strip()
    return marka, model, yil


def main(ham, cikis):
    os.makedirs(cikis, exist_ok=True)
    adlar = None
    for kume in ["train", "test"]:
        klasor = os.path.join(cikis, kume)
        os.makedirs(klasor, exist_ok=True)
        satirlar = []
        n = 0
        for dosya in sorted(glob.glob(os.path.join(ham, kume + "-*.parquet"))):
            if adlar is None:
                meta = json.loads(pl.read_parquet_metadata(dosya)["huggingface"])
                adlar = meta["info"]["features"]["label"]["names"]
            df = pl.read_parquet(dosya, columns=["image", "label"])
            for img, lab in zip(df["image"].to_list(), df["label"].to_list()):
                n += 1
                ad = "%05d.jpg" % n
                veri = img["bytes"]
                if veri[:2] != b"\xff\xd8":
                    raise SystemExit("JPEG degil: %s %s" % (kume, ad))
                with open(os.path.join(klasor, ad), "wb") as f:
                    f.write(veri)
                satirlar.append((ad, lab + 1))
            del df
        with open(os.path.join(cikis, kume + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dosya", "sinif"])
            w.writerows(satirlar)
        print(kume, n)
    with open(os.path.join(cikis, "siniflar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "tam_ad", "marka", "model", "yil"])
        for i, ad in enumerate(adlar):
            w.writerow([i + 1, ad, *ayir(ad)])
    print("sinif", len(adlar))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
