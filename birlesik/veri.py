import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(KOK)
D = os.path.join(KOK, "veri_dvm")
GIRIS = 224
YILLAR = np.arange(1990, 2020)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


class Birlesik:
    def __init__(self):
        b = np.load(os.path.join(D, "birlesik.npz"))
        self.yer, self.y, self.yil, self.kaynak, self.test = (b[k] for k in ("yer", "y", "yil", "kaynak", "test"))
        self.siniflar = [tuple(c) for c in b["siniflar"]]
        self.K = len(self.siniflar)
        self.yno = np.where((self.yil >= 1990) & (self.yil < 2020), self.yil - 1990, -1)
        self.bin = np.memmap(os.path.join(D, "birlesik.bin"), np.uint8, "r")
        self.h = ThreadPoolExecutor(8)

    def bolme(self):
        from sklearn.model_selection import StratifiedKFold
        e = np.flatnonzero(~self.test)
        return [(e[a], e[b]) for a, b in
                StratifiedKFold(5, shuffle=True, random_state=0).split(e, self.y[e])]

    def _oku(self, i):
        n, j, m = self.yer[i]
        I = np.asarray(Image.open(io.BytesIO(self.bin[n:n + j].tobytes())).convert("RGB"))
        M = np.asarray(Image.open(io.BytesIO(self.bin[n + j:n + j + m].tobytes())).convert("L"))
        return np.dstack([I, M])

    def oku(self, sira):
        return torch.from_numpy(np.stack(list(self.h.map(self._oku, sira))))

    def parcalar(self, sira, B):
        with ThreadPoolExecutor(3) as on:
            P = [sira[i:i + B] for i in range(0, len(sira), B)]
            bek = [on.submit(self.oku, p) for p in P[:4]]
            for k, p in enumerate(P):
                x = bek.pop(0).result()
                if k + 4 < len(P):
                    bek.append(on.submit(self.oku, P[k + 4]))
                yield p, x


def ayir(x):
    x = x.to(CIHAZ, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return x[:, :3], (x[:, 3:] > 0.5).float()


def norm(x):
    return (x - x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def olcum_girisi(x):
    I, M = ayir(x)
    return norm(F.interpolate(I * M + 1 - M, (GIRIS, GIRIS), mode="bilinear", antialias=True))


def egitim_girisi(x, sahne):
    I, M = ayir(x)
    n = len(I)
    r = lambda a, b: torch.empty(n, 1, 1, 1, device="cuda").uniform_(a, b)
    ince = 1 - F.max_pool2d(1 - M, 5, 1, 2)
    M = torch.where(r(0, 1) < 0.5, M, ince)
    z = r(0, 1)
    Z = torch.where(z < 0.6, torch.ones_like(I), torch.where(z < 0.75, torch.rand(n, 3, 1, 1, device="cuda"),
        F.interpolate(sahne.cuda().permute(0, 3, 1, 2).float() / 255, I.shape[2:], mode="bilinear")))
    x = I * r(0.7, 1.3) * M + Z * (1 - M)
    s = r(0.7, 1.05).flatten()
    ayna = torch.where(torch.rand(n, device="cuda") < 0.5, -1.0, 1.0)
    a = torch.empty(n, device="cuda").uniform_(-0.1, 0.1)
    A = torch.zeros(n, 2, 3, device="cuda")
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1] = s * ayna * a.cos(), -s * a.sin(), s * a.sin(), s * a.cos()
    pay = (1 - s).clamp(min=0)
    A[:, 0, 2] = pay * (2 * torch.rand(n, device="cuda") - 1)
    A[:, 1, 2] = pay * (2 * torch.rand(n, device="cuda") - 1)
    x = F.grid_sample(x, F.affine_grid(A, (n, 3, GIRIS, GIRIS), align_corners=False), align_corners=False,
                      padding_mode="border")
    gri = x.mean(1, keepdim=True)
    x = gri + (x - gri) * r(0.4, 1.4)
    return norm(x.clamp(0, 1))
