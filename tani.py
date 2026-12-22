import sys

import torch

from ortak import siniflar
from ozellik_cikar import foto_oku
from resnet_egit import DOSYA, ag_kur, tahmin

ag = ag_kur()
ag.load_state_dict(torch.load(DOSYA, weights_only=True))
P = tahmin(ag, foto_oku(sys.argv[1])[None])[0]
S = siniflar()
print("En olasi 5 tahmin:")
for i, k in enumerate(P.argsort(descending=True)[:5].tolist()):
    print(f"  {i + 1}. {S[k]['marka']} | {S[k]['model']} | {S[k]['yil']}   %{100 * float(P[k]):.1f}")
