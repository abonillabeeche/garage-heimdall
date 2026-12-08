# Tuning tools

Offline scripts for tuning on saved full-resolution frames (grab one from `GET /raw.jpg`). Run them inside the image so they use the same models:

```bash
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/doortest.py /g/frames      # door-area similarity matrix
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/ocrtest2.py /g/frames/*.jpg # detect-then-zoom plate OCR
podman run --rm -v $PWD:/g:Z garage-heimdall:rocm python3 /g/tools/dettest.py /g/frames/*.jpg  # vehicle detections (RT-DETR v1 vs v2)
```

The door/parking fractions inside the scripts are the defaults; edit them to match your `areas`.
