import os
import sys
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torchvision.models import ResNet50_Weights, resnet50

from veri import CIHAZ, YILLAR, Birlesik, egitim_girisi, olcum_girisi
from lojistik import olcumler
from ortak import MODEL, goruntuler, kaydet, oku

DOSYA = os.path.join(MODEL, "birlesik.pt")


def ag_kur(K, agirlik=None):
    ag = resnet50(weights=agirlik)
    ag.fc = torch.nn.Linear(2048, K + len(YILLAR))
    return ag.to(CIHAZ)


@torch.inference_mode()
def tahmin(ag, V, sira):
    ag.eval()
    P, Y = [], []
    with torch.autocast("cuda"):
        for _, x in V.parcalar(sira, 128):
            z = ag(olcum_girisi(x)).float()
            P.append(torch.softmax(z[:, :V.K], 1))
            Y.append(torch.softmax(z[:, V.K:], 1))
    return torch.cat(P), torch.cat(Y)


def main(tur, epoch):
    torch.backends.cudnn.benchmark = True
    V = Birlesik()
    sahneler = goruntuler("train")
    e, d = V.bolme()[tur - 1]
    n = np.bincount(V.y[e], minlength=V.K)
    w = 1 / np.sqrt(n[V.y[e]])
    B = 64
    adim = len(e) // B
    ag = ag_kur(V.K, ResNet50_Weights.IMAGENET1K_V2)
    opt = torch.optim.SGD(ag.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4, nesterov=True)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 0.04, total_steps=epoch * adim, pct_start=0.15)
    olcek = torch.amp.GradScaler("cuda")
    ara, ad = os.path.join(MODEL, f"birlesik_ara{tur}.pt"), f"birlesik_egitim{tur}.json"
    kayit, bas = [], 1
    if os.path.exists(ara):
        c = torch.load(ara, weights_only=True)
        ag.load_state_dict(c["ag"]), opt.load_state_dict(c["opt"]), plan.load_state_dict(c["plan"])
        olcek.load_state_dict(c["olcek"])
        kayit, bas = oku(ad)["epochlar"], c["ep"] + 1
    olc = np.sort(np.random.default_rng(0).choice(e, 5000, replace=False))
    for ep in range(bas, epoch + 1):
        torch.manual_seed(ep)
        rng = np.random.default_rng(ep)
        t0 = time.time()
        ag.train()
        s = rng.choice(e, adim * B, p=w / w.sum())
        for k, (j, x) in enumerate(V.parcalar(s, B)):
            b = rng.integers(0, len(sahneler) - B)
            x = egitim_girisi(x, torch.from_numpy(np.array(sahneler[b:b + B, ::2, ::2])))
            y, yil = torch.as_tensor(V.y[j]).cuda(), torch.as_tensor(V.yno[j]).cuda()
            with torch.autocast("cuda"):
                z = ag(x)
                kayip = cross_entropy(z[:, :V.K], y) + 0.3 * cross_entropy(z[:, V.K:], yil, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            plan.step()
            if k == 100:
                print(f"hiz {100 * B / (time.time() - t0):.0f} foto/sn, epoch basina {adim} adim", flush=True)
        re, rd = (olcumler(tahmin(ag, V, q)[0], V.y[q]) for q in (olc, d))
        kayit.append({"epoch": ep, "egitim": re, "dogrulama": rd})
        print(f"epoch {ep:2d} egitim %{re['dogruluk']:.1f} dogrulama %{rd['dogruluk']:.1f} "
              f"kareler {re['kareler']:.3f} / {rd['kareler']:.3f} {time.time() - t0:.0f} sn", flush=True)
        torch.save({"ag": ag.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(),
                    "olcek": olcek.state_dict(), "ep": ep}, ara + ".yeni")
        os.replace(ara + ".yeni", ara)
        kaydet(ad, {"epochlar": kayit})
    P, Y = tahmin(ag, V, d)
    np.savez(os.path.join(os.path.dirname(V.bin.filename), f"dogrulama{tur}.npz"),
             d=d, p=P.argmax(1).cpu().numpy(), yil=Y.argmax(1).cpu().numpy(),
             kareler=olcumler(P, V.y[d])["kareler"])
    if tur == 1:
        torch.save(ag.state_dict(), DOSYA)
    os.remove(ara)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 10)
