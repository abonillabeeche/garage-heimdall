import cv2, sys, torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
for mp in [m for m in ("/models/rtdetr_r18vd", "/models/rtdetr_v2_r18vd") if __import__("os").path.isdir(m)]:
    p = AutoImageProcessor.from_pretrained(mp); m = AutoModelForObjectDetection.from_pretrained(mp).eval()
    for fn in sys.argv[1:]:
        f = cv2.imread(fn); h, w = f.shape[:2]; rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        with torch.no_grad(): o = m(**p(images=rgb, return_tensors="pt"))
        r = p.post_process_object_detection(o, target_sizes=torch.tensor([rgb.shape[:2]]), threshold=0.25)[0]
        out = [(m.config.id2label[int(l)], round(float(s), 2), [round(v, 2) for v in (b[0]/w, b[1]/h, b[2]/w, b[3]/h)]) for s, l, b in zip(r["scores"], r["labels"], r["boxes"].tolist())
               if m.config.id2label[int(l)] in ("car", "truck", "bus") and (b[2]-b[0])*(b[3]-b[1]) < 0.4*w*h]
        print(mp.split('/')[-1], fn.split('/')[-1][:12], out)
