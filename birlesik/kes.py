import numpy as np
import torch
from PIL import Image

CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
BOY = 300
ARAC = [3, 6, 8]
_ag = None


def ag():
    global _ag
    if _ag is None:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        _ag = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                       min_size=400, max_size=640, box_detections_per_img=20).eval().to(CIHAZ)
    return _ag


def yerlestir(I, M):
    yy, xx = np.nonzero(M)
    x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    I = np.where(M[..., None], I, 255).astype(np.uint8)[y0:y1, x0:x1]
    M = M[y0:y1, x0:x1]
    k = 0.96 * BOY / max(I.shape[:2])
    w, h = max(1, round(I.shape[1] * k)), max(1, round(I.shape[0] * k))
    a = Image.new("RGB", (BOY, BOY), "white")
    m = Image.new("L", (BOY, BOY), 0)
    yer = ((BOY - w) // 2, (BOY - h) // 2)
    a.paste(Image.fromarray(I).resize((w, h), Image.BILINEAR), yer)
    m.paste(Image.fromarray((M * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), yer)
    return a, m.point(lambda v: 255 * (v > 127))


@torch.inference_mode()
def kes(resimler):
    kucuk = []
    for r in resimler:
        r = r.convert("RGB")
        r.thumbnail((640, 640))
        kucuk.append(np.asarray(r))
    with torch.autocast("cuda", enabled=CIHAZ == "cuda"):
        S = ag()([torch.from_numpy(k.copy()).to(CIHAZ).permute(2, 0, 1).float() / 255 for k in kucuk])
    sonuc = []
    for I, s in zip(kucuk, S):
        en, alan = None, 0.0
        for kutu, et, p, m in zip(s["boxes"], s["labels"].tolist(), s["scores"].tolist(), s["masks"]):
            if et in ARAC and p > 0.5:
                b = float((kutu[2] - kutu[0]) * (kutu[3] - kutu[1])) * p
                if b > alan:
                    en, alan = m, b
        if en is None:
            sonuc.append(None)
            continue
        M = (en[0] > 0.5).cpu().numpy()
        sonuc.append(yerlestir(I, M) if M.sum() > 400 else None)
    return sonuc
