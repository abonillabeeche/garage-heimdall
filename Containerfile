# Garage Heimdall on SUSE BCI Python 3.13.
#
#   AMD ROCm (Strix Halo / gfx1151):
#     podman build --build-arg TORCH_INDEX=https://repo.amd.com/rocm/whl/gfx1151/ --build-arg EXTRA_PKGS=gcc-c++ -t garage-heimdall:rocm .
#   NVIDIA CUDA:
#     podman build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t garage-heimdall:cuda .
#   CPU only (works, ~5-10x slower per frame):
#     podman build -t garage-heimdall:cpu .
FROM registry.suse.com/bci/python:3.13

# EXTRA_PKGS: ROCm needs gcc-c++ (MIOpen compiles kernels at run time with hipRTC and needs the C++ headers).
ARG EXTRA_PKGS=""
RUN zypper -n in --no-recommends libatomic1 libgomp1 libnuma1 libdrm2 libdrm_amdgpu1 ${EXTRA_PKGS} && zypper clean -a

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --index-url ${TORCH_INDEX} torch torchvision
COPY app/requirements.txt /tmp/requirements.txt
# rapidocr pulls the GUI build of OpenCV; replace it with the headless one (no X11/GL libraries in the image)
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip uninstall -y opencv-python && pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless==5.1.0.95" && \
    python3 -c "from rapidocr_onnxruntime import RapidOCR; RapidOCR()"

# Models, baked in so the container runs offline:
#  - RT-DETR v2 R18 (COCO, Apache-2.0) for vehicles, people and pets
#  - YuNet (face detection, MIT) + SFace (face embeddings, Apache-2.0) from the OpenCV Zoo
#  - PP-OCR (Apache-2.0) ships inside rapidocr-onnxruntime
RUN python3 -c "from transformers import AutoImageProcessor as P, AutoModelForObjectDetection as M; r='PekingU/rtdetr_v2_r18vd'; \
P.from_pretrained(r).save_pretrained('/models/rtdetr_v2_r18vd'); M.from_pretrained(r).save_pretrained('/models/rtdetr_v2_r18vd')" && rm -rf /root/.cache
#  - SigLIP 2 so400m (Apache-2.0), fp16: zero-shot second opinion on person/pet sightings (VERIFIER_PATH)
RUN python3 -c "import torch; from transformers import AutoModel as M, AutoProcessor as P; r='google/siglip2-so400m-patch14-384'; \
P.from_pretrained(r).save_pretrained('/models/siglip2-so400m-patch14-384'); M.from_pretrained(r, dtype=torch.float16).save_pretrained('/models/siglip2-so400m-patch14-384')" && rm -rf /root/.cache
RUN mkdir -p /models/face && python3 -c "import urllib.request as u, os; b='https://github.com/opencv/opencv_zoo/raw/main/models/'; \
[u.urlretrieve(b + d + '/' + f, '/models/face/' + f) for d, f in (('face_detection_yunet', 'face_detection_yunet_2023mar.onnx'), ('face_recognition_sface', 'face_recognition_sface_2021dec.onnx'))]; \
assert all(os.path.getsize('/models/face/' + f) > 200000 for f in os.listdir('/models/face'))"

COPY app/heimdall.py app/index.html app/settings.html /app/
COPY app/static/ /app/static/
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 DATA_DIR=/data HEIMDALL_CONFIG=/config/heimdall.json
VOLUME /data
EXPOSE 8080 9100
CMD ["python3", "/app/heimdall.py"]
