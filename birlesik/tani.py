import csv
import os
import sys

import numpy as np
import torch
from PIL import Image

from veri import CIHAZ, KOK, YILLAR, olcum_girisi
from egit import DOSYA, ag_kur
from kes import kes

with open(os.path.join(KOK, "birlesik", "siniflar.csv"), encoding="utf-8") as f:
    S = [(r["marka"], r["model"]) for r in csv.DictReader(f)]
ag = ag_kur(len(S))
ag.load_state_dict(torch.load(DOSYA, map_location=CIHAZ, weights_only=True))
ag.eval()
for yol in sys.argv[1:]:
    print("\n" + os.path.basename(yol))
    k = kes([Image.open(yol)])[0]
    if k is None:
        print("  Fotografta araba bulunamadi.")
        continue
    x = torch.from_numpy(np.dstack([np.asarray(k[0]), np.asarray(k[1])]))[None]
    with torch.inference_mode():
        z = ag(olcum_girisi(x))[0]
    P, Y = torch.softmax(z[:len(S)], 0), torch.softmax(z[len(S):], 0)
    for i, j in enumerate(P.argsort(descending=True)[:5].tolist()):
        print(f"  {i + 1}. {S[j][0]} {S[j][1]}   %{100 * float(P[j]):.1f}")
    print("  Yil:", ", ".join(f"{YILLAR[j]} (%{100 * float(Y[j]):.0f})" for j in Y.argsort(descending=True)[:3].tolist()))
