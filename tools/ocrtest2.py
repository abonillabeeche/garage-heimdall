import cv2, sys, time, numpy as np
from rapidocr_onnxruntime import RapidOCR
o = RapidOCR()
for fn in sys.argv[1:]:
    f = cv2.imread(fn); h, w = f.shape[:2]
    x0, y0 = int(0.24*w), int(0.24*h)
    roi = f[y0:int(0.84*h), x0:int(0.79*w)]
    t = time.time()
    dets, _ = o(roi, use_det=True, use_cls=False, use_rec=False)
    out = []
    for it in (dets or []):
        pts = it if np.array(it, dtype=object).shape == (4, 2) else it[0]
        pts = np.array(pts); bx1, by1 = pts.min(0); bx2, by2 = pts.max(0)
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 15 or bw > 400 or bh > 120: continue
        # widen: the plate logo splits the text, so take ~ plate width around the box
        cx = (bx1 + bx2) / 2; pw = max(bw * 1.4, bh * 4.2)
        cx1, cx2 = int(max(0, cx - pw / 2)), int(min(roi.shape[1], cx + pw / 2))
        cy1, cy2 = int(max(0, by1 - bh * 0.35)), int(min(roi.shape[0], by2 + bh * 0.35))
        crop = roi[cy1:cy2, cx1:cx2]
        crop = cv2.resize(crop, None, fx=96 / crop.shape[0], fy=96 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
        r, _ = o(crop, use_det=False, use_cls=False, use_rec=True)
        out.append(((int(bx1 + x0), int(by1 + y0)), r))
    print(fn.split('/')[-1], f"{time.time() - t:.2f}s", out)
