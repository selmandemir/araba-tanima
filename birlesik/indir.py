import json
import os
import urllib.request as ag
import zipfile
from concurrent.futures import ThreadPoolExecutor

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEDEF = os.path.join(KOK, "veri_dvm")
AD = "multabench/extended-img-reg-dvm-car"


def indir(d):
    yol = os.path.join(HEDEF, d["rfilename"])
    if not (os.path.exists(yol) and os.path.getsize(yol) == d["size"]):
        ag.urlretrieve(f"https://huggingface.co/datasets/{AD}/resolve/main/{d['rfilename']}", yol + ".yarim")
        assert os.path.getsize(yol + ".yarim") == d["size"], yol
        os.replace(yol + ".yarim", yol)
    if yol.endswith(".zip"):
        with zipfile.ZipFile(yol) as z:
            assert z.testzip() is None, yol
            return len(z.namelist())
    return 0


if __name__ == "__main__":
    os.makedirs(HEDEF, exist_ok=True)
    liste = json.load(ag.urlopen(f"https://huggingface.co/api/datasets/{AD}?blobs=true"))["siblings"]
    liste = [d for d in liste if d["rfilename"].endswith((".zip", ".parquet", ".md"))]
    with ThreadPoolExecutor(4) as h:
        print("fotograf:", sum(h.map(indir, liste)), "dosya:", len(liste))
