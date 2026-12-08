import cv2, sys, time
from rapidocr_onnxruntime import RapidOCR
o = RapidOCR()
for fn in sys.argv[1:]:
    f = cv2.imread(fn); h, w = f.shape[:2]
    roi = f[int(0.24*h):int(0.84*h), int(0.24*w):int(0.79*w)]
    for k in (1.0, 1.5, 2.0):
        im = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k != 1 else roi
        t = time.time(); r, _ = o(im); dt = time.time() - t
        print(fn.split('/')[-1], f"x{k}: {dt:.2f}s", [(t_, round(float(s), 2)) for _, t_, s in (r or [])])
