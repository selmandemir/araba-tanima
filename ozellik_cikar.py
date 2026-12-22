import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from ortak import H, KOK, ONBELLEK, W, etiketler, goruntuler


def foto_oku(yol):
    im = Image.open(yol)
    im.draft("RGB", (W, H))
    return np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))


def hog_renk(I):
    from skimage.color import rgb2gray, rgb2hsv
    from skimage.feature import hog
    k = np.asarray(Image.fromarray(I).resize((160, 120), Image.BILINEAR))
    h = hog(rgb2gray(k), orientations=9, pixels_per_cell=(10, 10),
            cells_per_block=(2, 2), block_norm="L2-Hys", transform_sqrt=False)
    hsv = rgb2hsv(k)
    r, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 3, 3), range=[(0, 1)] * 3)
    r = r.ravel() / r.sum()
    h, r = np.sqrt(h), np.sqrt(r)
    return np.concatenate([h / (np.linalg.norm(h) + 1e-9), 0.5 * r]).astype(np.float32)


def bir_foto(yol):
    I = foto_oku(yol)
    return I, hog_renk(I)


def klasik(kume):
    dosyalar, _ = etiketler(kume)
    yollar = [os.path.join(KOK, "veri", kume, d) for d in dosyalar]
    foto = np.lib.format.open_memmap(os.path.join(ONBELLEK, f"foto_{kume}.npy"), "w+",
                                     np.uint8, (len(yollar), H, W, 3))
    F = None
    with ProcessPoolExecutor(8) as havuz:
        for i, (I, f) in enumerate(havuz.map(bir_foto, yollar, chunksize=32)):
            if F is None:
                F = np.zeros((len(yollar), f.size), np.float32)
            foto[i], F[i] = I, f
    foto.flush()
    np.save(os.path.join(ONBELLEK, f"hogrenk_{kume}.npy"), F)
    print(kume, "hogrenk", F.shape, flush=True)


def resnet(kume):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50
    ag = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    ag.fc = torch.nn.Identity()
    ag = ag.eval().cuda()
    X = goruntuler(kume)
    F = []
    with torch.inference_mode(), torch.autocast("cuda"):
        for i in range(0, len(X), 64):
            F.append(ag(hazirla(X[i:i + 64])).float().cpu().numpy())
    F = np.concatenate(F)
    np.save(os.path.join(ONBELLEK, f"resnet_{kume}.npy"), F)
    print(kume, "resnet", F.shape, flush=True)


def hazirla(x):
    import torch
    x = torch.from_numpy(np.array(x)).cuda().permute(0, 3, 1, 2).float() / 255
    ort = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - ort) / std


if __name__ == "__main__":
    for kume in ("train", "test"):
        klasik(kume)
        resnet(kume)
