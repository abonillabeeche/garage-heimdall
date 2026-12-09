"""Appearance check on saved frames: how alike do vehicle crops look to Heimdall?

Usage (inside the container, or anywhere with the model):
  python3 tools/appeartest.py FRAME.jpg:x1,y1,x2,y2:label [FRAME.jpg:x1,y1,x2,y2:label ...]

Boxes are in the frame's own pixels (full resolution for *-raw.jpg captures). Prints the cosine similarity
matrix of the same embedding the app uses (RT-DETR backbone on a grey, contrast-normalised crop). Two crops of
the same vehicle should score clearly higher than crops of different vehicles; APPEAR_MIN (0.86) and
APPEAR_MARGIN (0.04) are the app's thresholds.
"""
import os, sys
import cv2, numpy as np, torch
from transformers import AutoModelForObjectDetection

model = AutoModelForObjectDetection.from_pretrained(os.environ.get("MODEL_PATH", "/models/rtdetr_v2_r18vd")).eval()
CL = cv2.createCLAHE(2.0, (4, 4))
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def embed(img, b):
    g = CL.apply(cv2.cvtColor(img[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2GRAY))
    x = torch.from_numpy(cv2.resize(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), (320, 160)).astype(np.float32) / 255).permute(2, 0, 1)
    with torch.no_grad():
        maps = model.model.backbone(((x - MEAN) / STD)[None], torch.ones(1, 160, 320, dtype=torch.long))
    fm = maps[-1][0] if isinstance(maps[-1], (tuple, list)) else maps[-1]
    v = getattr(fm, "tensors", fm).mean(dim=(-1, -2)).ravel().numpy()
    return v / (np.linalg.norm(v) + 1e-9)


items = []
for arg in sys.argv[1:]:
    fn, box, label = arg.rsplit(":", 2)
    items.append((label, embed(cv2.imread(fn), [int(v) for v in box.split(",")])))
print(" " * 18 + "".join(f"{l[:12]:>14}" for l, _ in items))
for l, v in items:
    print(f"{l[:16]:<18}" + "".join(f"{float(v @ w):>14.3f}" for _, w in items))
