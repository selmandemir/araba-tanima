import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torchvision.models import ResNet50_Weights, resnet50

from lojistik import olcumler
from ortak import K_SINIF, MODEL, ONBELLEK, TOHUM, etiketler, goruntuler, kaydet, oku
from ozellik_cikar import hazirla

DOSYA = os.path.join(MODEL, "resnet50_araba.pt")


def ag_kur(agirlik=None):
    ag = resnet50(weights=agirlik)
    ag.fc = torch.nn.Linear(2048, K_SINIF)
    return ag.cuda()


def cogalt(x):
    n = len(x)
    s = torch.empty(n, device="cuda").uniform_(0.7, 1.0)
    ayna = torch.where(torch.rand(n, device="cuda") < 0.5, -1.0, 1.0)
    A = torch.zeros(n, 2, 3, device="cuda")
    A[:, 0, 0], A[:, 1, 1] = s * ayna, s
    A[:, 0, 2] = (1 - s) * (2 * torch.rand(n, device="cuda") - 1)
    A[:, 1, 2] = (1 - s) * (2 * torch.rand(n, device="cuda") - 1)
    g = torch.nn.functional.affine_grid(A, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, g, align_corners=False, padding_mode="reflection")
    return x * torch.empty(n, 1, 1, 1, device="cuda").uniform_(0.8, 1.2)


@torch.inference_mode()
def tahmin(ag, X, sira=None):
    ag.eval()
    sira = np.arange(len(X)) if sira is None else np.sort(sira)
    P = []
    with torch.autocast("cuda"):
        for i in range(0, len(sira), 64):
            x = hazirla(X[sira[i:i + 64]])
            P.append(torch.softmax(ag(x).float(), 1))
    return torch.cat(P)


def main(epoch, tur=1):
    torch.manual_seed(TOHUM)
    rng = np.random.default_rng(TOHUM)
    X = np.array(goruntuler("train"))
    _, y = etiketler("train")
    e, d = list(StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(y, y))[tur - 1]
    dur = oku("resnet_egitim.json")["secilen_epoch"] if tur > 1 else epoch
    olc_e = rng.choice(e, len(d), replace=False)
    ag = ag_kur(ResNet50_Weights.IMAGENET1K_V2)
    govde = [p for a, p in ag.named_parameters() if not a.startswith("fc")]
    B = 32
    toplam = epoch * (len(e) // B)
    opt = torch.optim.SGD([{"params": govde}, {"params": ag.fc.parameters()}],
                          lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov=True)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [0.01, 0.05], total_steps=toplam, pct_start=0.15)
    olcek = torch.amp.GradScaler("cuda")
    kayit, en = [], -1
    for ep in range(1, dur + 1):
        t0 = time.time()
        ag.train()
        s = rng.permutation(e)
        for i in range(0, len(s) - B + 1, B):
            j = s[i:i + B]
            x = cogalt(hazirla(X[j]))
            hedef = torch.as_tensor(y[j], device="cuda")
            with torch.autocast("cuda"):
                kayip = torch.nn.functional.cross_entropy(ag(x), hedef)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            plan.step()
        if tur > 1:
            print(f"tur {tur} epoch {ep}/{dur}  {time.time() - t0:.0f} sn", flush=True)
            if ep == dur:
                P = tahmin(ag, X, d)
                np.save(os.path.join(ONBELLEK, f"resnet_tur{tur}.npy"), P.cpu().numpy())
                print("dogrulama", olcumler(P, y[np.sort(d)]), flush=True)
            continue
        re = olcumler(tahmin(ag, X, olc_e), y[np.sort(olc_e)])
        rd = olcumler(tahmin(ag, X, d), y[np.sort(d)])
        kayit.append({"epoch": ep, "egitim": re, "dogrulama": rd})
        print(f"epoch {ep:2d}  egitim %{re['dogruluk']:.1f}  dogrulama %{rd['dogruluk']:.1f}  "
              f"kareler {re['kareler']:.3f} / {rd['kareler']:.3f}  {time.time() - t0:.0f} sn", flush=True)
        if rd["dogruluk"] > en:
            en, en_ep = rd["dogruluk"], ep
            torch.save(ag.state_dict(), DOSYA)
        kaydet("resnet_egitim.json", {"secilen_epoch": en_ep, "epochlar": kayit})


if __name__ == "__main__":
    epoch = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    if len(sys.argv) < 3:
        main(epoch)
    for tur in map(int, sys.argv[2:]):
        if not os.path.exists(os.path.join(ONBELLEK, f"resnet_tur{tur}.npy")):
            main(epoch, tur)
