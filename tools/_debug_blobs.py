import sys
sys.path.insert(0, r'C:\Coding\DP\AI\projekt\launcher')
import cv2
import numpy as np
from method_scripts.yolo26_seg.config import get_effective_config
from method_scripts.yolo26_seg.inference import run_predict
from ultralytics import YOLO

DATASET = r'C:\Coding\DP\AI\Dataset\!masks_for_training'
W = r'C:\Coding\DP\AI\projekt\datasets\custom\masks_for_training_yolo\runs\yolo26m_seg_custom\weights\best.pt'
model = YOLO(W)
cfg = get_effective_config(None)
cfg["predict_confidence_floor"] = 0.04

def load_gt(path, shape):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m.ndim == 3:
        m = m[..., 0]
    h, w = shape
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m > 0

for folder, img_name, mask_name in [("1", "before.png", "Mask.png"), ("10", "before.png", "mask_to_edit.png")]:
    img = cv2.imread(rf'{DATASET}\{folder}\{img_name}', cv2.IMREAD_COLOR)
    gt = load_gt(rf'{DATASET}\{folder}\{mask_name}', img.shape[:2])
    res, ms, tc = run_predict(model, img, 'cuda', None, cfg)
    h, w = img.shape[:2]
    area = h * w
    print(f"--- {folder} ({w}x{h}), raw={res.boxes.xyxy.shape[0]}")
    order = np.argsort(-res.boxes.conf)
    for i in order:
        m = res.masks.data[i]
        a = int(m.sum())
        if a == 0:
            continue
        conf = float(res.boxes.conf[i])
        box = res.boxes.xyxy[i]
        bw, bh = box[2] - box[0], box[3] - box[1]
        fill = a / max(bw * bh, 1)
        frac = a / area
        gt_ov = (m & gt).sum() / a
        tag = "TP" if gt_ov >= 0.5 else ("~~" if gt_ov >= 0.1 else "FP")
        if frac < 0.01 and conf < 0.15:
            continue
        print(f"  {tag} conf={conf:.3f} frac={frac:.4f} fill={fill:.2f} gt_ov={gt_ov:.2f} box=({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f})")
