# Tuning tools

Offline scripts for tuning on saved full-resolution frames (grab one from `GET /raw.jpg`). Run them inside the image so they use the same models:

```bash
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/doortest.py /g/frames      # door-area similarity matrix
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/ocrtest2.py /g/frames/*.jpg # detect-then-zoom plate OCR
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/dettest.py /g/frames/*.jpg  # vehicle detections (RT-DETR v1 vs v2)
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/appeartest.py \
  /g/frames/a.jpg:700,660,1280,890:car-night /g/frames/b.jpg:720,570,1270,890:car-day        # vehicle look similarity matrix
```

The door/parking fractions inside the scripts are the defaults; edit them to match your `areas`.

## Icon

`icon/make_icon.py` builds `app/static/` from the Harvey mascot (head-and-helmet crop, 300×300 transparent PNG, from the harvey project's `docs/images/harvey.png`): the helmet is recoloured to the dashboard teal, the headlamp becomes a camera lens with a REC dot, and a shield badge is added.

```bash
python3 -m venv /tmp/iconvenv && /tmp/iconvenv/bin/pip install pillow numpy
/tmp/iconvenv/bin/python tools/icon/make_icon.py harvey-master.png app/static
```
