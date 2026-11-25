"""Deskriptor na hľadanie upravených kópií fotografie (SSCD disc_mixup, Pizzi et al., CVPR 2022).

Server (aplikacia/backend/copyDescriptor.js) ním dopĺňa dHash pri kontrole opakovane odoslanej
fotografie. dHash zachytí opätovné uloženie, zmenšenie, zmenu jasu a nálepku, ale nie zrkadlenie,
výrez ani pootočenie. Na 2 028 upravených kópiách 156 fotografií zachytil dHash 39 % kópií a dHash
spolu s SSCD 59 % pri rovnakej miere falošnej zhody s inou fotografiou toho istého miesta
(1 zo 138 dvojíc). Meranie a voľba prahu: tools/exp_reuse_detection.py, results/exp_reuse/README.md.

Predspracovanie je rovnaké ako pri meraní: orientácia podľa EXIF, zmenšenie na dlhšiu stranu
1 600 px, kratšia strana 288 px, normalizácia ImageNet. Model beží vždy vo FP32 — vo FP16 vráti
pre všetky snímky ten istý vektor.

Výstup je L2-normalizovaný 512-rozmerný vektor kvantovaný na int8 (každý vektor delený svojím
maximom v absolútnej hodnote, × 127) a zakódovaný do base64 (684 znakov). Kosínusová podobnosť
nezávisí od mierky, takže server ju počíta priamo z int8 hodnôt.

Váhy: weights/third_party/sscd/sscd_disc_mixup.torchscript.pt (licencia MIT, repozitár
facebookresearch/sscd-copy-detection); cestu možno zmeniť premennou SSCD_WEIGHTS.
"""
from __future__ import annotations

import base64
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_NAME = "sscd_disc_mixup"
DIM = 512
_DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "third_party" / "sscd" / "sscd_disc_mixup.torchscript.pt"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def weights_path() -> Path:
    return Path(os.environ.get("SSCD_WEIGHTS") or _DEFAULT_WEIGHTS)


def quantize(vector: np.ndarray) -> str:
    """L2-normalizovaný vektor → int8 (mierka podľa maxima) → base64."""
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    peak = float(np.abs(v).max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Deskriptor je nulový alebo neplatný.")
    q = np.clip(np.rint(v / peak * 127.0), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def dequantize(encoded: str) -> np.ndarray:
    q = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).astype(np.float32)
    return q / (np.linalg.norm(q) + 1e-12)


_TRANSFORM = None


def _prepare(path: Path):
    # Presne tá istá reťaz ako pri meraní (torchvision Resize na PIL), inak sa kosínus
    # voči nameraným deskriptorom rozíde až o 0,06 a prah 0,888 by neplatil.
    global _TRANSFORM
    import torchvision.transforms as T

    if _TRANSFORM is None:
        _TRANSFORM = T.Compose([T.Resize(288), T.ToTensor(),
                                T.Normalize(mean=_MEAN.tolist(), std=_STD.tolist())])
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((1600, 1600), Image.LANCZOS)
    return _TRANSFORM(im).unsqueeze(0)


class CopyDescriptor:
    def __init__(self, device: str = "cpu") -> None:
        import torch

        path = weights_path()
        if not path.exists():
            raise FileNotFoundError(f"Chýbajú váhy SSCD: {path}")
        # Konfigurácia API posiela aj „auto“ alebo „cuda:0“; bez GPU vždy CPU.
        if not device or device == "auto" or (str(device).startswith("cuda") and not torch.cuda.is_available()):
            device = "cuda" if (device == "auto" and torch.cuda.is_available()) else "cpu"
        self.device = device
        self.model = torch.jit.load(str(path), map_location=self.device).float().eval()
        self._lock = threading.Lock()

    def describe_file(self, path: Path) -> str:
        import torch

        x = _prepare(Path(path)).to(self.device, torch.float32)
        with self._lock, torch.no_grad():
            v = self.model(x).float().cpu().numpy()[0]
        v = v / (np.linalg.norm(v) + 1e-12)
        return quantize(v)
