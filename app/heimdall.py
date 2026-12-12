"""Garage Heimdall: a garage watcher for one RTSP camera, running on an edge box with a GPU.

The camera sits inside the garage and looks out through the door. Heimdall:
- Door: compares the door area with labelled reference frames (open / closed) using an edge-map similarity, with
  hysteresis. Closed references are learned automatically; open references come from the calibration buttons.
- Vehicles: RT-DETR (COCO) finds vehicle boxes in the parking area while the door is open. A background OCR loop finds
  text boxes in that area, zooms in and reads them (PP-OCR via RapidOCR); reads are matched to the registered plates
  (full plate with one wrong character, or a unique 3-character half). A vehicle that parks nose-in (no rear plate in
  view) is identified by appearance only on strong evidence. Who is home is settled per door cycle.
- People and pets: person / cat / dog boxes anywhere in the frame create sightings with a snapshot.
- Faces (optional): SFace embeddings matched against a Qdrant collection (for example the faces a Reachy Mini robot
  has enrolled). A name needs two matching frames in one visit.
- Summary (optional): an OpenAI-compatible LLM writes a short summary from the event log.
- Notifications (optional): events are POSTed as JSON to a webhook.

Settings: built-in defaults < config file (HEIMDALL_CONFIG, JSON) < settings saved from the web UI (DATA_DIR/settings.json).
State (vehicles, door cycles, events, snapshots, door references) persists in DATA_DIR. Serves :8080 (UI + API) and
:9100 (Prometheus metrics).
"""
import collections, concurrent.futures, copy, datetime, glob, json, os, re, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import torch
from prometheus_client import Counter, Gauge, Histogram, start_http_server
import onnxruntime as ort

OCR_THREADS = int(os.environ.get("OCR_THREADS", "4"))
_SessionOptions = ort.SessionOptions


def _capped_session_options():   # RapidOCR has no thread setting; onnxruntime would otherwise use every core
    o = _SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = OCR_THREADS, 1
    return o


ort.SessionOptions = _capped_session_options
from rapidocr_onnxruntime import RapidOCR  # noqa: E402  (must come after the patch)
from transformers import AutoImageProcessor, AutoModel, AutoModelForObjectDetection, AutoProcessor

VERSION = "0.1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("CAMERA_URL", "rtsp://localhost:8554/garage")
DATA = os.environ.get("DATA_DIR", "/data")
CONFIG_FILE = os.environ.get("HEIMDALL_CONFIG", "/config/heimdall.json")
SETTINGS_FILE = f"{DATA}/settings.json"
CAP_DIR = f"{DATA}/captures"
for d in ("snaps", "door/open", "door/closed", "captures"):
    os.makedirs(f"{DATA}/{d}", exist_ok=True)

# ---------------------------------------------------------------- settings
DEFAULTS = {
    "site": {"name": "Garage", "timezone": "America/New_York"},
    "vehicles": [],
    "areas": {"door": [0.25, 0.24, 0.78, 0.79], "parking": [0.24, 0.24, 0.79, 0.84], "spots": ["left", "right"]},
    "detection": {"fps": 5, "people": True, "cats": True, "dogs": True, "person_threshold": 0.45, "pet_threshold": 0.5, "vehicle_threshold": 0.3,
                  "person_cooldown": 60, "pet_cooldown": 90, "departure_window": 30, "min_frames": 3},
    "faces": {"enabled": bool(os.environ.get("QDRANT_URL")), "qdrant_url": os.environ.get("QDRANT_URL", ""),
              "collection": "face_embeddings", "threshold": 0.40, "min_face_px": 36, "aliases": {}, "refresh_seconds": 120,
              "min_matches": 1},   # matching frames before a name is announced (1 = the moment the face matches)
    "pets": [],   # [{"name": "Whiskers", "species": "cat", "white_markings": false}, ...] for best-effort naming in colour frames
    "summary": {"llm_url": os.environ.get("LLM_URL", ""), "model": os.environ.get("LLM_MODEL", "")},
    "notifications": {"webhook_url": "", "events": ["arrival", "departure", "face"], "public_url": ""},
    # pan/tilt garage camera: preset name (or token) to return to at startup and every ptz_return_minutes; "" = leave it alone
    "camera": {"ptz_preset": "", "ptz_profile": "profile_1", "ptz_return_minutes": 10},
    "driveway": {"enabled": True, "name": "Driveway", "rotate": 0, "area": [], "fps": 3,
                 "ptz_preset": "", "ptz_profile": "profile_1", "ptz_return_minutes": 10,
                 "park_seconds": 10, "move_fraction": 0.04},
    "retention": {"list_rows": 20, "events": 300, "snapshots": 800, "captures": 500},
    # second opinion on every new person/pet sighting (SigLIP 2, zero-shot); slower than timeout_ms = keep the detector's label
    "verifier": {"enabled": True, "timeout_ms": 2000},
}
EVENT_KINDS = ["door", "arrival", "departure", "absent", "person", "pet", "face", "vehicle", "capture"]
COLORS = ["#7f9cb8", "#e0b25c", "#5cc4e0", "#d97ab8", "#8fd36b", "#f08a5d"]


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "vehicle"


def normalize_vehicle(v, i):
    """Fill in a vehicle entry; accepts the short form {nickname, make, model, plate, parks}."""
    v = dict(v)
    v["make"], v["model"] = str(v.get("make", "")).strip(), str(v.get("model", "")).strip()
    v["year"] = str(v.get("year", "")).strip()
    v["nickname"] = str(v.get("nickname") or v.get("short") or v["model"] or f"Vehicle {i + 1}").strip()
    v["id"] = slug(v.get("id") or v["nickname"])
    plate = re.sub(r"\s+", " ", str(v.get("plate") or "").upper()).strip()
    v["plate"] = plate or None
    v["parks"] = v.get("parks") if v.get("parks") in ("back-in", "nose-in") else ("back-in" if plate else "nose-in")
    v["spot"] = v.get("spot") or (v.get("usual_spots") or [None])[0]
    v["color"] = v.get("color") or COLORS[i % len(COLORS)]
    v["name"] = " ".join(x for x in (v["make"], v["model"]) if x) or v["nickname"]
    v["short"] = v["nickname"]
    v["plate_visible"] = bool(v["plate"]) and v["parks"] == "back-in"
    return v


def validate(s):
    """Raise ValueError with a readable message when a settings document is not usable."""
    err = []
    for key in ("door", "parking"):
        r = s["areas"].get(key)
        if not (isinstance(r, list) and len(r) == 4 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in r) and r[0] < r[2] and r[1] < r[3]):
            err.append(f"areas.{key} must be [x1, y1, x2, y2] fractions with x1 < x2 and y1 < y2")
    if not (isinstance(s["areas"].get("spots"), list) and 1 <= len(s["areas"]["spots"]) <= 6):
        err.append("areas.spots must list 1 to 6 spot names")
    ids = [slug(v.get("id") or v.get("nickname") or v.get("short") or v.get("model") or "") for v in s["vehicles"]]
    if len(ids) != len(set(ids)):
        err.append("vehicle nicknames must be unique")
    for v in s["vehicles"]:
        p = re.sub(r"[^A-Z0-9]", "", str(v.get("plate") or "").upper())
        if p and not 4 <= len(p) <= 8:
            err.append(f"plate {v.get('plate')!r} should have 4 to 8 letters/digits")
    d = s["detection"]
    for k, lo, hi in (("fps", 1, 15), ("person_threshold", 0.1, 0.95), ("pet_threshold", 0.1, 0.95), ("vehicle_threshold", 0.1, 0.95), ("person_cooldown", 5, 3600),
                      ("pet_cooldown", 5, 3600), ("departure_window", 10, 600), ("min_frames", 1, 20)):
        if not isinstance(d.get(k), (int, float)) or not lo <= d[k] <= hi:
            err.append(f"detection.{k} must be between {lo} and {hi}")
    if not isinstance(s.get("pets"), list) or any(not isinstance(p, dict) or not str(p.get("name", "")).strip() or p.get("species") not in ("cat", "dog")
                                                  for p in s.get("pets", [])):
        err.append("pets must be a list of {name, species: cat|dog, white_markings: true|false}")
    if not 0.2 <= float(s["faces"].get("threshold", 0)) <= 0.9:
        err.append("faces.threshold must be between 0.2 and 0.9")
    dwc = s.get("driveway", {})
    a = dwc.get("area") or []
    if dwc.get("rotate", 0) not in (0, 90, 180, 270):
        err.append("driveway.rotate must be 0, 90, 180 or 270")
    if a and not (len(a) >= 3 and all(isinstance(p, list) and len(p) == 2 and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in p) for p in a)):
        err.append("driveway.area must be empty or a list of 3+ [x, y] fractions")
    if not isinstance(dwc.get("fps", 3), (int, float)) or not 1 <= dwc.get("fps", 3) <= 10:
        err.append("driveway.fps must be between 1 and 10")
    try:
        ZoneInfo(s["site"]["timezone"])
    except Exception:
        err.append(f"unknown timezone {s['site'].get('timezone')!r}")
    if err:
        raise ValueError("; ".join(err))


def load_settings():
    s = copy.deepcopy(DEFAULTS)
    if os.path.exists(CONFIG_FILE):
        s = deep_merge(s, json.load(open(CONFIG_FILE)))
    if os.path.exists(SETTINGS_FILE):
        try:
            s = deep_merge(s, json.load(open(SETTINGS_FILE)))
        except Exception as e:
            print("settings.json ignored:", e, flush=True)
    validate(s)
    return s


S = {}
SITE = TZ = DOOR_ROI = PARK = None
SPOTS, VEH, REG, FRAG = {}, {}, {}, {}


def apply_settings(s):
    """Recompute everything derived from the settings; safe to call while running."""
    global S, SITE, TZ, DOOR_ROI, PARK, SPOTS, VEH, REG, FRAG
    S = s
    SITE = s["site"]["name"]
    TZ = ZoneInfo(s["site"]["timezone"])
    DOOR_ROI = s["areas"]["door"]
    x1, y1, x2, y2 = s["areas"]["parking"]
    PARK = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    names = s["areas"]["spots"]
    step_w = (x2 - x1) / len(names)
    SPOTS = {n: np.array([[x1 + i * step_w, y1], [x1 + (i + 1) * step_w, y1], [x1 + (i + 1) * step_w, y2], [x1 + i * step_w, y2]], np.float32)
             for i, n in enumerate(names)}
    VEH = {v["id"]: v for v in (normalize_vehicle(v, i) for i, v in enumerate(s["vehicles"]))}
    REG = {canon(v["plate"]): k for k, v in VEH.items() if v.get("plate")}
    frag = collections.defaultdict(set)   # 3-char halves that belong to exactly one plate identify a vehicle at night
    for cp, k in REG.items():
        for f in (cp[:3], cp[3:]):
            if len(f) == 3:
                frag[f].add(k)
    FRAG = {f: next(iter(ks)) for f, ks in frag.items() if len(ks) == 1}
    for k in VEH:
        st["vehicles"].setdefault(k, {"home": None, "since": None, "last_seen": None, "how": None, "plate_read": None, "spot": None})
        vehicles.setdefault(k, {"seen": 0.0})


CONF = str.maketrans({"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1", "B": "8", "S": "5", "Z": "2", "G": "6"})


def canon(p):
    return re.sub(r"[^A-Z0-9]", "", p.upper()).translate(CONF)


# ---------------------------------------------------------------- models
dev = "cuda" if torch.cuda.is_available() else "cpu"
DEVNAME = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
MODELPATH = os.environ.get("MODEL_PATH", "/models/rtdetr_v2_r18vd")
proc = AutoImageProcessor.from_pretrained(MODELPATH)
model = AutoModelForObjectDetection.from_pretrained(MODELPATH).to(dev).eval()
_ocr = RapidOCR()
ocr_lock = threading.Lock()

# ---------------------------------------------------------------- verifier
# The detector is fast but loose: hair, car seats, bushes and leaf shadows come out as people or cats. Before a person
# or pet sighting is logged and announced, SigLIP 2 (zero-shot image-text matching) looks at the same crop the snapshot
# shows and picks the closest description. It can drop the sighting (nothing there) or swap person <-> pet. If it is
# not loaded, fails or takes longer than verifier.timeout_ms, the detector's label is used, so nothing is held back.
VERIFY_PATH = os.environ.get("VERIFIER_PATH", "/models/siglip2-so400m-patch14-384")
VERIFY_PROMPTS = {
    "person": ["a photo of a person", "a photo of a person seen from behind", "a photo of a child riding a bicycle",
               "a photo of a person partly hidden behind a car", "a photo of a person sitting in a car",
               "a close-up photo of curly hair on a person's head", "a photo of the back of a person's head",
               "a photo of blond hair on a person's head"],
    "cat": ["a photo of a cat", "an infrared night photo of a cat", "a blurry photo of a cat walking"],
    "dog": ["a photo of a dog", "an infrared night photo of a dog"],
    "none": ["a photo of an empty car seat inside a car", "a dark photo of a car interior through the window",
             "a photo of a golf cart seat", "a photo of a pickup truck bed", "a photo of an empty garage",
             "a photo of a parked bicycle", "a photo of a fan", "a photo of tools on a shelf",
             "a blurry photo of bushes and flowers", "a photo of leaf shadows on pavement", "a photo of an empty street",
             "a photo of a bag on the ground"],
}
verifier = {"state": "off", "model": None, "proc": None, "tf": None, "groups": [], "checked": 0, "rejected": 0,
            "relabelled": 0, "timeouts": 0, "ms": 0.0}
verify_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify")
verify_cache = []   # recent verdicts by camera + box, so a box that keeps flickering is judged once a minute, not every frame


def verifier_load():
    if not S.get("verifier", {}).get("enabled", True):
        verifier["state"] = "off"; return
    if not os.path.isdir(VERIFY_PATH):
        verifier["state"] = f"no model at {VERIFY_PATH}"; print("verifier:", verifier["state"], flush=True); return
    verifier["state"] = "loading"
    try:
        t0 = time.time()
        vp = AutoProcessor.from_pretrained(VERIFY_PATH)
        vm = AutoModel.from_pretrained(VERIFY_PATH, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        texts = [x for v in VERIFY_PROMPTS.values() for x in v]
        with gpu_lock, torch.no_grad():
            tin = vp(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(dev)
            tf = vm.get_text_features(**tin); tf = getattr(tf, "pooler_output", tf)
            tf = tf / tf.norm(dim=-1, keepdim=True)
        verifier.update(model=vm, proc=vp, tf=tf, groups=[k for k, v in VERIFY_PROMPTS.items() for _ in v])
        t1 = time.time()
        _verify_scores(np.zeros((216, 384, 3), np.uint8))   # warm-up: ROCm/MIOpen compiles its kernels on the first image
        verifier["state"] = "ready"
        print(f"verifier: warm-up {time.time() - t1:.1f}s", flush=True)
        print(f"verifier: SigLIP 2 ready in {time.time() - t0:.0f}s ({os.path.basename(VERIFY_PATH)}, {len(texts)} prompts)", flush=True)
    except Exception as e:
        verifier["state"] = f"error: {e!r}"[:200]; print("verifier:", verifier["state"], flush=True)


def _verify_scores(img):
    vm, vp = verifier["model"], verifier["proc"]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with gpu_lock, torch.no_grad():
        inp = vp(images=rgb, return_tensors="pt").to(dev)
        inp["pixel_values"] = inp["pixel_values"].to(verifier["tf"].dtype)
        f = vm.get_image_features(**inp); f = getattr(f, "pooler_output", f)
        f = f / f.norm(dim=-1, keepdim=True)
        p = torch.sigmoid((f @ verifier["tf"].T) * vm.logit_scale.exp() + vm.logit_bias)[0].float().cpu().tolist()
    out = {}
    for g, v in zip(verifier["groups"], p):
        out[g] = max(out.get(g, 0.0), v)
    return out


def verify(frame, box, label, cam):
    """Second opinion on a detection about to become a sighting. Returns (label, scores): the detector's label, the
    other species, or None for "nothing there". Unavailable, failing or slow: (label, None), i.e. the detector wins."""
    if verifier["state"] != "ready":
        return label, None
    t = now()
    verify_cache[:] = [c for c in verify_cache if t - c["t"] < 60]
    hit = next((c for c in verify_cache if c["cam"] == cam and c["det"] == label and iou(c["box"], box) > 0.6), None)
    if hit:
        return hit["label"], hit["scores"]
    crop = context_crop(frame, box)
    if crop.size == 0:
        return label, None
    t0 = time.time()
    fut = verify_pool.submit(_verify_scores, crop)
    try:
        sc = fut.result(timeout=S.get("verifier", {}).get("timeout_ms", 2000) / 1000)
    except concurrent.futures.TimeoutError:
        verifier["timeouts"] += 1
        print(f"verify: {cam} {label} took too long: kept the detector's label", flush=True)
        return label, None
    except Exception as e:
        print("verify error:", repr(e), flush=True)
        return label, None
    verifier["ms"] = round((time.time() - t0) * 1000)
    verifier["checked"] += 1
    best = max(sc, key=sc.get)
    D = S["detection"]
    if best == "none":
        out = None
    elif best == "person":
        out = "person"
    elif label in ("cat", "dog"):
        out = label                       # cat vs dog: the detector's own species rules already applied
    else:                                 # the detector said person, SigLIP sees a pet
        out = best if D.get(best + "s") else ("cat" if D.get("cats") else ("dog" if D.get("dogs") else None))
    if out is None:
        verifier["rejected"] += 1
    elif out != label:
        verifier["relabelled"] += 1
    scores = {k: round(v, 3) for k, v in sc.items()}
    print(f"verify: {cam} {label} -> {out or 'nothing'} {scores} {verifier['ms']}ms", flush=True)
    verify_cache.append({"cam": cam, "det": label, "box": list(box), "t": t, "label": out, "scores": scores})
    return out, scores


def pet_on_person(pb, persons):
    """A "pet" box that is really part of a person: it overlaps a person box a lot, or sits in the person's upper half
    (hair read as a cat). A cat at someone's feet sits in the lower half and is kept."""
    for b in persons:
        cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
        if iou(pb, b) > 0.3 or (b[0] <= cx <= b[2] and b[1] <= cy <= b[1] + 0.5 * (b[3] - b[1])):
            return True
    return False


def ocr(*a, **k):   # one engine, two camera pipelines: serialize the calls
    with ocr_lock:
        return _ocr(*a, **k)


def ocr_rec_batch(imgs):
    """Recognise many small text images in one call: [(text, score)]. About 40x faster than one call each."""
    if not imgs:
        return []
    with ocr_lock:
        return list(_ocr.text_recognizer(imgs)[0])


FMODELS = os.environ.get("FACE_MODELS", "/models/face")
face_det = cv2.FaceDetectorYN.create(f"{FMODELS}/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.8, 0.3, 50)
face_rec = cv2.FaceRecognizerSF.create(f"{FMODELS}/face_recognition_sface_2021dec.onnx", "")
faces = {"names": [], "embs": np.zeros((0, 128), np.float32), "loaded": None, "error": None, "people": []}
slock = threading.RLock()

g_door = Gauge("garage_door_open", "1 while the garage door is open, 0 closed")
g_door_score = Gauge("garage_door_closed_score", "Similarity of the door area to the closed references")
c_cycles = Counter("garage_door_cycles_total", "Door open/close cycles")
g_home = Gauge("garage_vehicle_home", "1 while the vehicle is home", ["vehicle"])
c_arr = Counter("garage_vehicle_arrivals_total", "Vehicle arrivals", ["vehicle"])
c_dep = Counter("garage_vehicle_departures_total", "Vehicle departures", ["vehicle"])
c_plates = Counter("garage_plate_reads_total", "Plate identifications", ["vehicle"])
c_seen = Counter("garage_sightings_total", "People and pet sightings", ["kind"])
c_faces = Counter("garage_faces_recognized_total", "People recognized by face", ["person"])
g_fps = Gauge("garage_detector_fps", "Frames analysed per second")
g_up = Gauge("garage_camera_up", "1 when the camera stream delivers frames")
h_lat = Histogram("garage_inference_seconds", "Detector time per frame", buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2))
g_info = Gauge("garage_model_info", "Models and device in use", ["version", "detector", "ocr", "device"])
g_info.labels(VERSION, "RT-DETR v2 R18", "PP-OCR (RapidOCR)", DEVNAME).set(1)

now = time.time


def ts(t=None, day=False):
    d = datetime.datetime.fromtimestamp(t or now(), TZ)
    return d.strftime("%a %H:%M:%S" if day else "%H:%M:%S")


def fmt(sec):
    sec = int(sec)
    if sec >= 86400:
        return f"{sec // 86400}d {sec % 86400 // 3600}h"
    if sec >= 3600:
        return f"{sec // 3600}h {sec % 3600 // 60:02d}m"
    return f"{sec // 60}m {sec % 60:02d}s"


# ---------------------------------------------------------------- persistent state
STATE_F = f"{DATA}/state.json"
st = {"door": {"open": None, "since": None}, "cycles": [], "events": [], "sightings": [], "nid": 0, "people_seen": {}, "vehicles": {}, "static_pets": []}
if os.path.exists(STATE_F):
    try:
        old = json.load(open(STATE_F))
        for k in ("door", "cycles", "events", "sightings", "nid", "people_seen", "vehicles", "static_pets"):
            st[k] = old.get(k, st[k])
    except Exception as e:
        print("state load failed:", e, flush=True)
vehicles = {}            # last time each known vehicle was in view (not persisted)


def save():
    with slock:
        tmp = STATE_F + ".tmp"
        json.dump(st, open(tmp, "w"))
        os.replace(tmp, STATE_F)


def nid():
    st["nid"] += 1
    return st["nid"]


def notify(ev):
    n = S["notifications"]
    if not n.get("webhook_url") or ev["kind"] not in n.get("events", []):
        return
    body = {"source": "garage-heimdall", "site": SITE} | {k: v for k, v in ev.items() if k != "t"}
    if ev.get("snap") and n.get("public_url"):
        body["snapshot_url"] = f"{n['public_url'].rstrip('/')}/snap/{ev['snap']}.jpg"

    def post():
        try:
            req = urllib.request.Request(n["webhook_url"], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=8).read()
        except Exception as e:
            print("webhook failed:", e, flush=True)
    threading.Thread(target=post, daemon=True).start()


def event(kind, text, snap=None, **kw):
    ev = {"t": now(), "time": ts(day=True), "kind": kind, "text": text, "snap": snap, **kw}
    with slock:
        st["events"].insert(0, ev)
        del st["events"][S["retention"]["events"]:]
    print(f"[{kind}] {text}", flush=True)
    save()
    notify(ev)


def context_crop(frame, box):
    """The box plus a margin, at least 16:9: what a snapshot shows, and what the verifier judges (context helps it)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw = max(x2 - x1, (y2 - y1) * 16 / 9) * 1.6
    bh = bw * 9 / 16
    x1, x2 = int(max(0, cx - bw / 2)), int(min(w, cx + bw / 2))
    y1, y2 = int(max(0, cy - bh / 2)), int(min(h, cy + bh / 2))
    return frame[y1:y2, x1:x2]


def snapshot(frame, box=None):
    i = nid()
    img = frame if box is None else context_crop(frame, box)
    cv2.imwrite(f"{DATA}/snaps/{i}.jpg", cv2.resize(img, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 82])
    for f in sorted(glob.glob(f"{DATA}/snaps/*.jpg"), key=os.path.getmtime)[:-S["retention"]["snapshots"]]:
        os.remove(f)
    return i


# ---------------------------------------------------------------- door
door = {"dark": False, "votes": collections.deque(maxlen=int(os.environ.get("DOOR_VOTES", "12"))), "closed_score": 0.0,
        "open_score": 0.0, "learned": 0.0, "cycle_seen": set()}
refs = {"open": [], "closed": []}


def door_feat(img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(DOOR_ROI[0] * w), int(DOOR_ROI[1] * h), int(DOOR_ROI[2] * w), int(DOOR_ROI[3] * h)
    g = cv2.resize(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
    door["dark"] = float(g.mean()) < 22 or float(g.std()) < 9   # lights going off / IR switch-over: no information
    g = cv2.equalizeHist(g)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return ((e - e.mean()) / (e.std() + 1e-6)).ravel()


def load_refs():
    for lab in refs:
        refs[lab] = [(f, door_feat(cv2.imread(f))) for f in sorted(glob.glob(f"{DATA}/door/{lab}/*.jpg")) if cv2.imread(f) is not None]
    print(f"door references: {len(refs['open'])} open, {len(refs['closed'])} closed", flush=True)


def add_ref(lab, frame):
    f = f"{DATA}/door/{lab}/{int(now())}.jpg"
    cv2.imwrite(f, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    refs[lab].append((f, door_feat(frame)))
    if len(refs[lab]) > 60:  # keep the first ones (usually hand-labelled) and the newest
        os.remove(refs[lab].pop(5)[0])


def score(feat, lab):
    return max((float(np.dot(feat, r)) / len(feat) for _, r in refs[lab]), default=0.0)


def door_step(frame):
    """Returns True while the door is open (after hysteresis)."""
    f = door_feat(frame)
    cs, os_ = score(f, "closed"), score(f, "open")
    door.update(closed_score=round(cs, 2), open_score=round(os_, 2))
    cy = st["cycles"][0] if st["cycles"] and st["door"]["open"] else None
    if cy and cy.get("closed") is None and not door["dark"]:
        cy["cs_n"] = cy.get("cs_n", 0) + 1; cy["cs_hi"] = cy.get("cs_hi", 0) + (cs >= 0.5)
    g_door_score.set(cs)
    if door["dark"] or not refs["closed"]:
        vote = None          # no information, or not calibrated yet
    elif cs >= 0.5 and cs > os_:
        vote = "closed"
    elif cs < 0.3 and (os_ >= 0.25 or cs < 0.15):
        vote = "open"
    else:
        vote = None          # motion blur, headlights, someone in front of the door: keep the current state
    door["votes"].append(vote)
    if len(door["votes"]) == door["votes"].maxlen and len(set(door["votes"])) == 1 and vote:
        new = vote == "open"
        if new != st["door"]["open"]:
            set_door(new, frame)
        # only closed frames are learned automatically: the closed door looks the same every time, while an open
        # frame can be anything (people, cars, light), so open references come from the calibration buttons only
        stable = now() - (st["door"].get("since") or now()) > 60
        if stable and vote == "closed" and now() - door["learned"] > 1800 and 0.5 <= cs < 0.8 and not someone_in_view():
            add_ref("closed", frame); door["learned"] = now()
    return bool(st["door"]["open"])


def someone_in_view():
    o = live.get("objects", {})
    return bool(o.get("person") or o.get("cat") or o.get("dog"))


def at_home():
    return [k for k, v in st["vehicles"].items() if v.get("home") and k in VEH]


def set_door(is_open, frame):
    t = now()
    with slock:
        prev = st["door"]["open"]
        st["door"].update(open=is_open, since=t)
        snap = snapshot(cv2.resize(frame, (1280, 720)))
        if is_open:
            st["cycles"].insert(0, {"id": snap, "opened": t, "closed": None, "at_open": at_home(), "at_close": None, "changes": []})
            del st["cycles"][200:]
            door["cycle_seen"] = set()
            c_cycles.inc()
        elif st["cycles"] and st["cycles"][0]["closed"] is None:
            cy = st["cycles"][0]
            settle_cycle(t, frame)
            cy.update(closed=t, at_close=at_home(), close_snap=snap)
    g_door.set(int(is_open))
    event("door", ("Garage door opened" if is_open else "Garage door closed") if prev is not None
          else f"Door state learned: {'open' if is_open else 'closed'}", snap=snap)


# ---------------------------------------------------------------- detection
def detect(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with gpu_lock, torch.no_grad():
        inp = proc(images=rgb, return_tensors="pt").to(dev)
        out = model(**inp)
        res = proc.post_process_object_detection(out, target_sizes=torch.tensor([rgb.shape[:2]]).to(dev), threshold=0.25)[0]
    return [(model.config.id2label[int(l)], b.tolist(), float(s)) for b, l, s in zip(res["boxes"].cpu(), res["labels"].cpu(), res["scores"].cpu())]


# ---------------------------------------------------------------- appearance
# A vehicle seen from the front shows no plate in many states, so plates alone can't name it. Each vehicle gets a
# small set of reference embeddings (RT-DETR's own backbone, mean-pooled, on a grey contrast-normalised crop so
# daylight colour and night infrared compare). They are learned from plate-confirmed sightings, from "This is …"
# on the dashboard and from captured frames. A track is named by look only with a clear margin over every other
# vehicle that could be in view.
APPEAR_FILE = f"{DATA}/appearance.json"
APPEAR_MIN = float(os.environ.get("APPEAR_MIN", "0.86"))        # best vehicle's score must reach this
APPEAR_MARGIN = float(os.environ.get("APPEAR_MARGIN", "0.04"))  # ... and beat every other candidate by this much
APPEAR_REFS = int(os.environ.get("APPEAR_REFS", "40"))          # references kept per vehicle
APPEAR_EVERY = float(os.environ.get("APPEAR_EVERY", "1.0"))     # seconds between embeddings of one track
appear = {"refs": {}}          # vehicle id -> [{"v": [...], "src": "plate|manual|capture", "t": epoch}]
gpu_lock = threading.Lock()
APP_CLAHE = cv2.createCLAHE(2.0, (4, 4))
_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def embed(frame, box):
    """Unit appearance vector for the vehicle in box (None if the crop is too small)."""
    x1, y1 = int(max(0, box[0])), int(max(0, box[1]))
    x2, y2 = int(min(frame.shape[1], box[2])), int(min(frame.shape[0], box[3]))
    if x2 - x1 < 40 or y2 - y1 < 30:
        return None
    g = APP_CLAHE.apply(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY))
    x = torch.from_numpy(cv2.resize(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), (320, 160)).astype(np.float32) / 255).permute(2, 0, 1)
    x = ((x - _MEAN) / _STD)[None].to(dev)
    with gpu_lock, torch.no_grad():
        maps = model.model.backbone(x, torch.ones(1, 160, 320, dtype=torch.long, device=dev))
    fm = maps[-1][0] if isinstance(maps[-1], (tuple, list)) else maps[-1]
    v = getattr(fm, "tensors", fm).mean(dim=(-1, -2)).ravel().float().cpu().numpy()
    return v / (np.linalg.norm(v) + 1e-9)


def load_appearance():
    try:
        appear["refs"] = json.load(open(APPEAR_FILE)).get("refs", {})
    except FileNotFoundError:
        appear["refs"] = {}
    except Exception as e:
        print("appearance.json ignored:", e, flush=True)
    print("appearance references:", {k: len(v) for k, v in appear["refs"].items()}, flush=True)


def save_appearance(store=None, path=None):
    store, path = store or appear, path or APPEAR_FILE
    tmp = path + ".tmp"
    json.dump(store, open(tmp, "w")); os.replace(tmp, path)


def appear_learn(vid, vec, src, store=None, path=None):
    """Keep vec as a reference for vid unless it duplicates one. Manual and capture labels outlive automatic ones.
    store/path select another camera's references (the driveway camera keeps its own: other angle, other light)."""
    store = store or appear
    if vec is None or vid not in VEH:
        return False
    refs = store["refs"].setdefault(vid, [])
    if any(float(np.dot(vec, np.asarray(r["v"]))) > 0.985 for r in refs):
        return False
    refs.append({"v": [round(float(x), 5) for x in vec], "src": src, "t": int(now())})
    while len(refs) > APPEAR_REFS:
        auto = [i for i, r in enumerate(refs) if r["src"] == "plate"]
        refs.pop(auto[0] if auto else 0)
    save_appearance(store, path)
    return True


def appear_scores(vec, cands=None, store=None):
    """{vehicle id: score}, score = mean of the 3 best reference similarities, for vehicles that have references."""
    out = {}
    for vid, refs in (store or appear)["refs"].items():
        if vid in VEH and refs and (cands is None or vid in cands):
            sims = sorted((float(np.dot(vec, np.asarray(r["v"]))) for r in refs), reverse=True)[:3]
            out[vid] = sum(sims) / len(sims)
    return out


def edit1(a, b):
    """True when a and b differ by at most one substitution, insertion or deletion."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def match_plate(text):
    """(vehicle id or None, 'full' | 'partial') for OCR text from one plate. One wrong, missing or extra
    character is tolerated: the state logo in the middle of a plate often reads as a letter."""
    s = canon(text)
    for cp, vid in REG.items():
        n = len(cp)
        for m in (n, n + 1, n - 1):
            if any(edit1(s[i:i + m], cp) for i in range(max(1, len(s) - m + 1)) if len(s[i:i + m]) == m):
                return vid, "full"
    hits = {FRAG[s[i:i + 3]] for i in range(len(s) - 2) if s[i:i + 3] in FRAG}
    return (hits.pop(), "partial") if len(hits) == 1 else (None, None)


def ocr_pass(frame):
    """Find text boxes in the parking area (plates), zoom into each, read it. Returns items in frame coordinates."""
    h, w = frame.shape[:2]
    x0, y0 = int(PARK[:, 0].min() * w), int(PARK[:, 1].min() * h)
    roi = frame[y0:int(PARK[:, 1].max() * h), x0:int(PARK[:, 0].max() * w)]
    dets, _ = ocr(roi, use_det=True, use_cls=False, use_rec=False)
    items = []
    for it in (dets or []):
        pts = np.array(it if np.array(it, dtype=object).shape == (4, 2) else it[0], np.float32)
        bx1, by1 = pts.min(0); bx2, by2 = pts.max(0)
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 12 or bh < 6 or bw > 0.2 * w or bw / max(bh, 1) > 8:
            continue
        cx, pw = (bx1 + bx2) / 2, max(bw * 1.4, bh * 4.2)   # a plate logo can split the text: take a plate-wide crop
        cx1, cx2 = int(max(0, cx - pw / 2)), int(min(roi.shape[1], cx + pw / 2))
        cy1, cy2 = int(max(0, by1 - bh * 0.35)), int(min(roi.shape[0], by2 + bh * 0.35))
        crop = roi[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, None, fx=96 / crop.shape[0], fy=96 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
        r, _ = ocr(crop, use_det=False, use_cls=False, use_rec=True)
        txt = "".join(x[1] if isinstance(x, (list, tuple)) and len(x) >= 2 and isinstance(x[1], str)
                      else (x[0] if isinstance(x, (list, tuple)) and isinstance(x[0], str) else "") for x in (r or []))
        vid, how = match_plate(txt) if txt else (None, None)
        items.append({"box": (cx1 + x0, cy1 + y0, cx2 + x0, cy2 + y0), "text": txt, "vid": vid, "how": how})
    items += vehicle_ocr(frame, items)
    return items


CLAHE = cv2.createCLAHE(3.0, (8, 8))


def vehicle_ocr(frame, found):
    """Read the lower part of each vehicle box on its own, contrast-boosted. The scene-wide pass shrinks the whole
    parking area to the text detector's input size, which loses small or far plates (a truck parked on the driveway)."""
    out = []
    if time.time() - plates["veh_t"] < VEH_OCR_INTERVAL:
        return out
    plates["veh_t"] = time.time()
    for b in list(live.get("vboxes_need", [])):
        if any(i["vid"] and inside(i["box"], b) for i in found):
            continue   # this vehicle's plate was already read
        x1, x2 = int(max(0, b[0])), int(min(frame.shape[1], b[2]))
        y1, y2 = int(b[1] + 0.35 * (b[3] - b[1])), int(min(frame.shape[0], b[3] + 0.05 * (b[3] - b[1])))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        k = max(1.0, 640 / crop.shape[1])
        if k > 1:
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
        res, _ = ocr(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        if not any(len(canon(r[1])) >= 3 for r in (res or [])):
            res, _ = ocr(crop)   # a lit plate at night can read better without the contrast boost
        for pts, txt, sc in (res or []):
            if len(canon(txt)) < 3:
                continue
            pts = np.array(pts, np.float32) / k
            bx1, by1 = pts.min(0); bx2, by2 = pts.max(0)
            vid, how = match_plate(txt)
            out.append({"box": (x1 + bx1, y1 + by1, x1 + bx2, y1 + by2), "text": txt, "vid": vid, "how": how})
    return out


plates = {"items": [], "t": 0.0, "n": 0, "veh_t": 0.0}
OCR_INTERVAL = float(os.environ.get("OCR_INTERVAL", "0.7"))      # seconds between OCR passes while the door is open
VEH_OCR_INTERVAL = float(os.environ.get("VEH_OCR_INTERVAL", "1.5"))   # seconds between per-vehicle passes (unread vehicles only)


def ocr_worker():
    while True:
        raw = live.get("raw")
        if raw is None or not st["door"]["open"] or not VEH:
            time.sleep(0.5); continue
        t0 = time.time()
        try:
            items = ocr_pass(raw)
            plates.update(items=items, t=now()); plates["n"] += 1
        except Exception as e:
            print("ocr error:", repr(e), flush=True); time.sleep(1)
        time.sleep(max(OCR_INTERVAL - (time.time() - t0), 0.05))   # pace the loop: plates don't change faster than this


def in_poly(poly, frame, pt):
    h, w = frame.shape[:2]
    return cv2.pointPolygonTest((poly * [w, h]).astype(np.int32), pt, False) >= 0


def spot_of(frame, box):
    c = ((box[0] + box[2]) / 2, box[3] - (box[3] - box[1]) * 0.15)
    return next((k for k, p in SPOTS.items() if in_poly(p, frame, c)), None)


def t_recent(x):
    return now() - x.get("last", 0) < 2


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6)


def contained(a, b):
    """Share of box a that lies inside box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-6)


def inside(item_box, vbox):
    cx, cy = (item_box[0] + item_box[2]) / 2, (item_box[1] + item_box[3]) / 2
    return vbox[0] <= cx <= vbox[2] and vbox[1] + 0.3 * (vbox[3] - vbox[1]) <= cy <= vbox[3] + 20


tracks = []          # short-lived vehicle tracks: box, plate votes, text evidence, identity
last_sight = collections.defaultdict(float)
streak = collections.defaultdict(int)
recent_people = []   # (t, [person boxes]) on the garage camera over the last 10 s
spot_seen = {}
live = {"jpg": None, "up": False, "fps": 0.0, "ms": 0, "objects": {}}
NOPLATE_FRAMES = int(os.environ.get("NOPLATE_FRAMES", "30"))
NOPLATE_OCR = int(os.environ.get("NOPLATE_OCR", "10"))


def identify(tr):
    """Plate first; then the vehicle's learned look; then spot continuity for a vehicle already home (unless the
    look clearly says otherwise); a vehicle with no plate in view by elimination only when one candidate is left."""
    taken = {t["id"] for t in tracks if t is not tr and t["id"]}
    if tr["plates"]:
        vid, n = tr["plates"].most_common(1)[0]
        if vid and n >= 2 and vid not in taken and vid in VEH:
            return vid, "plate"
    if tr["n"] < 8:
        return None, None
    cands = [k for k in VEH if k not in taken]
    scores = appear_scores(tr["emb"], cands) if tr.get("emb") is not None and tr.get("emb_n", 0) >= 3 else {}
    tr["look"] = {k: round(v, 3) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])}
    best = max(scores, key=scores.get) if scores else None
    if best:
        second = max((v for k, v in scores.items() if k != best), default=0.0)
        unknown = [k for k in cands if k not in scores]   # never seen: can't be ruled out by look
        if scores[best] >= APPEAR_MIN and scores[best] - second >= APPEAR_MARGIN and not unknown:
            return best, "appearance"

    def look_disagrees(k):
        return bool(best) and best != k and k in scores and scores[best] - scores[k] >= APPEAR_MARGIN

    if tr["spot"]:
        same = [k for k, v in st["vehicles"].items() if k in VEH and v.get("home") and v.get("spot") == tr["spot"] and k not in taken]
        if len(same) == 1 and not look_disagrees(same[0]):
            return same[0], st["vehicles"][same[0]].get("how") or "spot"
    # No plate in view after many OCR passes (an unreadable plate still shows as text). That is a nose-in vehicle
    # OR any vehicle facing the camera (no front plates in many states), so every vehicle not in view is a candidate.
    if tr["n"] >= NOPLATE_FRAMES and tr["ocr_passes"] >= NOPLATE_OCR and tr["text_seen"] == 0:
        left = [k for k in cands if not look_disagrees(k)]
        if len(left) == 1:
            return left[0], "appearance"
    return None, None


def arrive(k, how, t, frame, box):
    v = st["vehicles"][k]
    v.update(home=True, since=t, how=how)
    c_arr.labels(k).inc(); g_home.labels(k).set(1)
    with slock:
        if st["cycles"] and st["cycles"][0]["closed"] is None:
            st["cycles"][0]["changes"].append({"vehicle": k, "change": "arrived", "time": ts(t)})
    detail = {"plate": f" (plate {VEH[k]['plate']})", "appearance": " (identified by appearance)"}.get(how, "")
    tr = next((x for x in tracks if x["id"] == k), None)
    moved = False
    if tr and tr.get("first_box"):  # drove in view (centre moved > 6% of the frame width) vs. parked all along
        fb, fw = tr["first_box"], frame.shape[1]
        moved = abs((fb[0] + fb[2]) / 2 - (box[0] + box[2]) / 2) > 0.06 * fw or abs(fb[3] - box[3]) > 0.06 * fw
    event("arrival", f"{VEH[k]['nickname']} {'arrived' if moved else 'is home'}{detail}", snap=snapshot(frame, box), vehicle=k)


def depart(k, t, frame, when=None):
    v = st["vehicles"][k]
    when = when or t
    dur = when - v["since"] if v.get("since") else None
    v.update(home=False, since=when)
    c_dep.labels(k).inc(); g_home.labels(k).set(0)
    with slock:
        if st["cycles"] and st["cycles"][0]["closed"] is None:
            st["cycles"][0]["changes"].append({"vehicle": k, "change": "left", "time": ts(when)})
    event("departure", f"{VEH[k]['nickname']} left" + (f" after {fmt(dur)} at home" if dur and dur > 60 else ""),
          snap=snapshot(cv2.resize(frame, (1280, 720))), vehicle=k)


def settle_cycle(t, frame, window=None):
    """At door close (or every minute while left open): home vehicles not seen in the last `window` s have left,
    unless an unidentified vehicle still sits in their spot. Skipped when the door mostly still looked closed."""
    window = window or S["detection"]["departure_window"]
    cy = st["cycles"][0] if st["cycles"] else None
    if not cy or t - cy["opened"] < 15:
        return
    if cy.get("cs_n") and cy.get("cs_hi", 0) / cy["cs_n"] > 0.3:
        print(f"settle skipped: door looked closed in {cy['cs_hi']}/{cy['cs_n']} frames of this cycle", flush=True)
        return
    occupied = {sp for sp, last in spot_seen.items() if t - last < window}
    for k, v in st["vehicles"].items():
        if k not in VEH or not v.get("home") or t - vehicles[k]["seen"] < window or v.get("spot") in occupied:
            continue
        if k in door["cycle_seen"]:
            depart(k, t, frame, when=vehicles[k]["seen"])
        else:
            v.update(home=False, since=t); g_home.labels(k).set(0)
            event("absent", f"{VEH[k]['nickname']} not seen while the door was open: marked away", vehicle=k)


COL = {"person": (255, 170, 60), "cat": (230, 120, 255), "dog": (230, 120, 255)}
pet_watch = []      # candidate pet boxes that may be furniture: box, first, last, n
STATIC_SECONDS = int(os.environ.get("STATIC_PET_SECONDS", "45"))
PERSON_STATIC_SECONDS = int(os.environ.get("STATIC_PERSON_SECONDS", "120"))
STATIC_TTL = 6 * 3600   # auto-learned object spots expire; ones marked with "Not a pet" are kept


def pet_filter(dets, t, cam="garage"):
    """Drop pet/person boxes on objects that never move (a white fan read as a cat, a seat headrest read as a person).
    A box that keeps coming back to the same place (15+ hits over STATIC_SECONDS, gaps up to 2 min) is remembered as an object; it can also be marked by hand (POST /api/pets/ignore)."""
    static = st.setdefault("static_pets", [])
    static[:] = [x for x in static if x.get("how") != "auto" or t - x.get("t", 0) < STATIC_TTL]   # a napping cat isn't furniture forever
    keep, ignored = [], []
    for d in dets:
        lab, b, sc = d
        if any(x.get("camera", "garage") == cam and iou(b, x["box"]) > 0.5 for x in static):
            ignored.append(d); continue
        person = lab == "person"   # people stand still too: a person box must be near pixel-identical for longer
        need_s, need_iou = (PERSON_STATIC_SECONDS, 0.85) if person else (STATIC_SECONDS, 0.75)
        c = next((c for c in pet_watch if c["cam"] == cam and c["person"] == person and iou(c["box"], b) > need_iou), None)
        if c is None:
            pet_watch.append({"box": b, "first": t, "last": t, "n": 1, "person": person, "cam": cam})
        else:
            c.update(last=t, n=c["n"] + 1)
            if t - c["first"] >= need_s and c["n"] >= 15:   # detections flicker: count hits, not consecutive frames
                with slock:
                    static.append({"box": [round(v) for v in c["box"]], "since": ts(t, day=True), "t": t, "label": lab, "how": "auto", "camera": cam})
                pet_watch.remove(c)
                print(f"{cam} {lab} box at {[round(v) for v in b]} has not moved for {need_s}s: ignored as an object", flush=True)
                ignored.append(d); continue
        keep.append(d)
    pet_watch[:] = [c for c in pet_watch if c["cam"] != cam or t - c["last"] < 120]   # an object is only detected now and then
    return keep, ignored


def pet_name(frame, box, species):
    """Best-effort name from the household pets list, only in colour frames. A pet with "coat": "orange" is named when
    the box is mostly orange fur; otherwise, among the remaining pets of the species, one with white markings and one
    without are told apart by the white-fur share. Returns (name or None, white-fur ratio)."""
    pets = [p for p in S.get("pets", []) if p.get("species") == species]
    if not pets:
        return None, 0.0
    x1, y1, x2, y2 = [int(v) for v in box]
    c = frame[max(0, y1):y2, max(0, x1):x2]
    if c.size == 0 or min(c.shape[:2]) < 40:
        return None, 0.0
    if np.abs(c[::4, ::4, 0].astype(int) - c[::4, ::4, 2].astype(int)).mean() < 3:
        return None, 0.0   # infrared: no colour to go by
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    white = float(((hsv[:, :, 2] > 170) & (hsv[:, :, 1] < 45)).mean())
    orange = float(((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 25) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 90)).mean())   # pale ginger too
    gingers = [p for p in pets if p.get("coat") == "orange"]
    if gingers:
        if orange >= float(os.environ.get("PET_ORANGE_RATIO", "0.12")):
            return (gingers[0]["name"] if len(gingers) == 1 else None), white
        pets = [p for p in pets if p.get("coat") != "orange"]
        if not pets:
            return None, white
    if len(pets) == 1:
        return pets[0]["name"], white
    marked = [p for p in pets if p.get("white_markings")]
    plain = [p for p in pets if not p.get("white_markings")]
    if len(marked) == 1 and len(plain) == 1:
        cut, gap = float(os.environ.get("PET_WHITE_RATIO", "0.12")), float(os.environ.get("PET_WHITE_MARGIN", "0.04"))
        if abs(white - cut) < gap:
            return None, white   # too close to call: just "cat"
        return (marked[0] if white >= cut else plain[0])["name"], white
    return None, white


def merge(boxes, drop_containers=False):
    out = []
    for lab, b, s in sorted(boxes, key=lambda x: -x[2]):
        if all(iou(b, o[1]) < 0.5 for o in out):
            out.append((lab, b, s))
    if drop_containers:  # a big box that swallows another vehicle box (house, two vehicles seen as one bus)
        def cover(small, big):
            ix = max(0, min(small[2], big[2]) - max(small[0], big[0])); iy = max(0, min(small[3], big[3]) - max(small[1], big[1]))
            return ix * iy / ((small[2] - small[0]) * (small[3] - small[1]) + 1e-6)
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        out = [o for o in out if not any(p is not o and area(p[1]) < 0.7 * area(o[1]) and cover(p[1], o[1]) > 0.8 for p in out)]
    return out


# ---------------------------------------------------------------- faces
def load_faces():
    """Pull enrolled people (payload.name + SFace 128-D vectors) from a Qdrant collection."""
    f = S["faces"]
    if not f.get("enabled") or not f.get("qdrant_url"):
        faces.update(names=[], embs=np.zeros((0, 128), np.float32), people=[], error="face recognition is off")
        return
    try:
        pts, off, base = [], None, f["qdrant_url"].rstrip("/")
        while True:
            body = {"limit": 256, "with_payload": True, "with_vector": True} | ({"offset": off} if off else {})
            req = urllib.request.Request(f"{base}/collections/{f['collection']}/points/scroll", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=6))["result"]
            pts += r["points"]; off = r.get("next_page_offset")
            if not off:
                break
        pts = [p for p in pts if p.get("payload", {}).get("name") and p.get("vector")]
        e = np.array([p["vector"] for p in pts], np.float32).reshape(-1, 128)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        names = [f.get("aliases", {}).get(p["payload"]["name"], p["payload"]["name"]) for p in pts]
        faces.update(names=names, embs=e, loaded=now(), error=None, people=sorted(set(names)))
        print(f"faces: {len(pts)} embeddings for {faces['people']}", flush=True)
    except Exception as ex:
        faces["error"] = str(ex); print("faces load failed:", ex, flush=True)


def faces_worker():
    while True:
        load_faces(); time.sleep(int(S["faces"].get("refresh_seconds", 120)))


who = {"votes": collections.Counter(), "last_person": 0.0, "announced": {}, "seen": {}, "logged": 0.0, "cand": None}


face_lock = threading.Lock()


def face_id(frame, box):
    """(name or None, score, face box in frame) for the largest face in the upper part of a person box."""
    with face_lock:   # the YuNet detector keeps its input size between calls; two cameras share it
        return _face_id(frame, box)


def _face_id(frame, box):
    if not len(faces["embs"]):
        return None, 0.0, None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bh = y2 - y1
    cx1, cy1 = int(max(0, x1 - 0.1 * (x2 - x1))), int(max(0, y1 - 0.05 * bh))
    cx2, cy2 = int(min(w, x2 + 0.1 * (x2 - x1))), int(min(h, y1 + 0.6 * bh))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None, 0.0, None
    k = min(1.0, 960 / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=k, fy=k) if k < 1 else crop
    face_det.setInputSize((small.shape[1], small.shape[0]))
    _, fs = face_det.detect(small)
    if fs is None or not len(fs):
        return None, 0.0, None
    f = max(fs, key=lambda r: r[2] * r[3]).copy()
    f[:14] /= k                                    # back to crop coordinates
    if f[2] < S["faces"]["min_face_px"]:
        return None, 0.0, None
    feat = face_rec.feature(face_rec.alignCrop(crop, f)).ravel().astype(np.float32)
    feat /= np.linalg.norm(feat) + 1e-9
    sims = faces["embs"] @ feat
    i = int(np.argmax(sims))
    who["cand"] = faces["names"][i]
    fb = (cx1 + f[0], cy1 + f[1], cx1 + f[0] + f[2], cy1 + f[1] + f[3])
    return (faces["names"][i] if sims[i] >= S["faces"]["threshold"] else None), float(sims[i]), fb


def recognise(frame, out, pp_dets, t):
    """Face match on person boxes; a name needs 2 matching frames in the same visit before it is announced."""
    if t - who["last_person"] > 8:
        who["votes"].clear()
    persons = [b for l, b, _ in pp_dets if l == "person"]
    if persons:
        who["last_person"] = t
    for b in persons:
        name, sc, fb = face_id(frame, b)
        if fb is None:
            continue
        if t - who["logged"] > 1.0:   # one diagnostic line per second: the closest match even below the threshold
            who["logged"] = t
            ir = bool(np.abs(frame[::8, ::8, 0].astype(int) - frame[::8, ::8, 2].astype(int)).mean() < 3)
            print(f"face seen: match={name or '-'} closest={who['cand']} score={sc:.2f} width={int(fb[2] - fb[0])}px ir={ir}", flush=True)
        col = (60, 220, 120) if name else (200, 200, 200)
        cv2.rectangle(out, (int(fb[0]), int(fb[1])), (int(fb[2]), int(fb[3])), col, 3)
        cv2.putText(out, f"{name} {sc:.2f}" if name else f"face {sc:.2f}", (int(fb[0]), int(fb[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
        if not name:
            continue
        who["votes"][name] += 1
        who["seen"][name] = t
        with slock:
            st["people_seen"][name] = t
        if who["votes"][name] >= S["faces"].get("min_matches", 1) and t - who["announced"].get(name, 0) > S["detection"]["person_cooldown"] * 5:
            who["announced"][name] = t
            sid = snapshot(frame, b)
            with slock:
                recent = next((x for x in st["sightings"] if x["kind"] == "person" and t - x["t"] < 30 and not x.get("name")), None)
                if recent:
                    recent["name"] = name; recent["score"] = round(sc, 2)
                else:
                    st["sightings"].insert(0, {"id": sid, "kind": "person", "count": 1, "time": ts(t, day=True), "t": t,
                                               "door": "open" if st["door"]["open"] else "closed", "name": name, "score": round(sc, 2)})
            c_faces.labels(name).inc()
            event("face", f"{name} recognized (face match {sc:.2f})", snap=sid, person=name)


# ---------------------------------------------------------------- per-frame pipeline
def step(frame):
    t = now()
    h, w = frame.shape[:2]
    D = S["detection"]
    is_open = door_step(frame)
    dets = detect(frame)
    out = frame.copy()
    counts = collections.Counter()
    kinds = {"person"} if D["people"] else set()
    kinds |= ({"cat"} if D["cats"] else set()) | ({"dog"} if D["dogs"] else set())
    if D["cats"] != D["dogs"]:   # one species at home: the detector mixes cats and dogs up, so read either as that species
        only = "cat" if D["cats"] else "dog"
        dets = [(only if l in ("cat", "dog") else l, b, s) for l, b, s in dets]
    pp_dets = merge([(l, b, s) for l, b, s in dets if l in kinds
                     and s >= (D.get("pet_threshold", D["person_threshold"]) if l in ("cat", "dog") else D["person_threshold"])])  # one label per object
    pp_dets, ignored = pet_filter(pp_dets, t)
    persons_now = [b for l, b, _ in pp_dets if l == "person"]
    if persons_now:
        recent_people.append((t, persons_now))
    recent_people[:] = [x for x in recent_people if t - x[0] < 10]
    near = [b for _, bs in recent_people for b in bs]
    on_person = [d for d in pp_dets if d[0] in ("cat", "dog") and pet_on_person(d[1], near)]
    if on_person:   # hair or a hoodie read as a cat: part of someone seen in the last 10 s
        pp_dets = [d for d in pp_dets if d not in on_person]
        ignored += on_person
    live["pets_now"] = [b for l, b, _ in pp_dets]
    for lab, b, sc in ignored:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (120, 120, 120), 2)
    for lab, b, sc in pp_dets:   # people and pets: anywhere in the frame, door open or closed
        counts[lab] += 1
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL[lab], 4)
        cv2.putText(out, f"{lab} {sc:.2f}", (int(b[0]) + 6, int(b[1]) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COL[lab], 3)
    for lab in ("person", "cat", "dog"):
        streak[lab] = streak[lab] + 1 if counts[lab] else 0
    for lab, n in counts.items():
        kind = "pet" if lab in ("cat", "dog") else "person"
        if streak[lab] < D["min_frames"]:   # a blur in front of the lens is one frame; a real visitor stays a few
            continue
        if t - last_sight[lab] > (D["pet_cooldown"] if kind == "pet" else D["person_cooldown"]):
            box, dsc = max(((b, s) for l, b, s in pp_dets if l == lab), key=lambda x: (x[0][2] - x[0][0]) * (x[0][3] - x[0][1]))
            vlab, vsc = verify(frame, box, lab, "garage")
            if vlab is None:
                continue   # nothing there: no sighting; the verdict is cached for a minute
            if vlab != lab:
                if t - last_sight[vlab] <= (D["pet_cooldown"] if vlab in ("cat", "dog") else D["person_cooldown"]):
                    last_sight[lab] = t
                    continue
                last_sight[vlab] = t
                lab, n = vlab, 1
                kind = "pet" if lab in ("cat", "dog") else "person"
            sid = snapshot(frame, box)
            pname, white = pet_name(frame, box, lab) if kind == "pet" and n == 1 else (None, 0.0)
            if kind == "pet":
                print(f"pet seen: {lab} name={pname or '-'} white={white:.3f} box={[round(v) for v in box]}", flush=True)
            with slock:
                st["sightings"].insert(0, {"id": sid, "kind": lab, "count": n, "time": ts(t, day=True), "t": t,
                                           "door": "open" if is_open else "closed", "box": [round(v) for v in box], "det_score": round(dsc, 2)}
                                     | ({"name": pname, "guess": True} if pname else {}) | ({"verified": vsc} if vsc else {}))
                del st["sightings"][120:]
            c_seen.labels(lab).inc()
            what = {"person": "Person", "cat": "Cat", "dog": "Dog"}[lab] + ("s" if n > 1 else "")
            event(kind, f"{n if n > 1 else ''} {what} seen".strip() + (f" (probably {pname})" if pname else "")
                  + (" in the garage" if not is_open else ""), snap=sid, **({"pet": pname} if pname else {}))
        last_sight[lab] = t
    if counts.get("person") and len(faces["embs"]):
        try:
            recognise(frame, out, pp_dets, t)
        except Exception as e:
            print("face error:", repr(e), flush=True)
    vb = []
    if is_open:   # vehicles, class-agnostic: the detector flips car/truck/bus on large EVs, especially at night
        vb = merge([(l, b, s) for l, b, s in dets if l in ("car", "truck", "bus") and s >= D["vehicle_threshold"]
                    and 0.02 * w * h < (b[2] - b[0]) * (b[3] - b[1]) < 0.4 * w * h
                    and in_poly(PARK, frame, ((b[0] + b[2]) / 2, b[3]))], drop_containers=True)
    fresh_ocr = plates["t"]
    for lab, b, sc in vb:
        tr = max(tracks, key=lambda x: iou(x["box"], b), default=None)
        if tr is None or iou(tr["box"], b) < 0.3:
            # the box can jump (a person walking past, the detector re-fitting a big EV): same spot, nearby centre and
            # not already matched this frame means the same vehicle, so it keeps its plate votes and identity
            sp = spot_of(frame, b)
            near = [x for x in tracks if x.get("last") != t and sp and x["spot"] == sp
                    and abs((x["box"][0] + x["box"][2]) / 2 - (b[0] + b[2]) / 2) < 0.25 * (b[2] - b[0])]
            tr = near[0] if near else None
        if tr is None:
            tr = {"box": b, "first_box": b, "plates": collections.Counter(), "n": 0, "id": None, "how": None,
                  "ocr_passes": 0, "ocr_t": 0.0, "text_seen": 0, "spot": None, "emb": None, "emb_n": 0, "emb_t": 0.0,
                  "learned": False}
            tracks.append(tr)
        tr.update(box=b, last=t)
        tr["n"] += 1
        tr["spot"] = spot_of(frame, b) or tr["spot"]
        if tr["spot"]:
            spot_seen[tr["spot"]] = t
        if fresh_ocr > tr["ocr_t"] and fresh_ocr > t - 2:
            tr["ocr_t"] = fresh_ocr; tr["ocr_passes"] += 1
            mine = [i for i in plates["items"] if inside(i["box"], b)]
            if any(len(canon(i["text"])) >= 3 for i in mine):   # plate-like text, not a stray glyph
                tr["text_seen"] += 1
            for i in mine:
                if i["vid"]:
                    tr["plates"][i["vid"]] += 1
                pb = i["box"]
                cv2.rectangle(out, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (0, 220, 255), 3)
        if t - tr.get("emb_t", 0.0) >= APPEAR_EVERY and (tr["how"] != "plate" or not tr.get("learned")):
            tr["emb_t"] = t
            try:
                e = embed(frame, b)
            except Exception as ex:
                e = None; print("embed error:", repr(ex), flush=True)
            if e is not None:   # running average over the visit: steadier than one frame
                tr["emb"] = e if tr.get("emb") is None else (0.7 * tr["emb"] + 0.3 * e) / np.linalg.norm(0.7 * tr["emb"] + 0.3 * e)
                tr["emb_n"] = tr.get("emb_n", 0) + 1
        vid, how = identify(tr)
        if vid and (tr["id"] != vid or (how == "plate" and tr["how"] != "plate")):
            tr["id"], tr["how"] = vid, how
            if how == "plate":
                c_plates.labels(vid).inc()
                st["vehicles"][vid]["plate_read"] = VEH[vid]["plate"]
        if tr["how"] == "plate" and not tr.get("learned") and tr.get("emb_n", 0) >= 3:
            tr["learned"] = appear_learn(tr["id"], tr["emb"], "plate") or True   # once per visit
        if tr["id"] in VEH:
            k = tr["id"]
            vehicles[k]["seen"] = t
            door["cycle_seen"].add(k)
            v = st["vehicles"][k]
            v.update(last_seen=t, spot=spot_of(frame, b) or v.get("spot"))
            if tr["how"] in ("plate", "appearance"):
                v["how"] = tr["how"]
            if not v.get("home"):
                arrive(k, tr["how"], t, frame, b)
        name = VEH[tr["id"]]["nickname"] if tr["id"] in VEH else "vehicle"
        tag = name + (f"  {VEH[tr['id']]['plate']}" if tr["how"] == "plate" and tr["id"] in VEH
                      else ("  (appearance)" if tr["how"] == "appearance" else ("" if tr["id"] else "  identifying...")))
        col = (48, 186, 120) if tr["id"] else (0, 200, 255)
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 5)
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[0]) + 30 + 25 * len(tag), int(b[1]) + 54), col, -1)
        cv2.putText(out, tag, (int(b[0]) + 12, int(b[1]) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
    tracks[:] = [x for x in tracks if t - x.get("last", t) < 6]
    live["vboxes_need"] = [x["box"] for x in tracks if x.get("last") == t and x.get("how") != "plate"]   # still to be read
    live["tracks"] = [{"i": i, "box": [round(v) for v in x["box"]], "id": x["id"], "how": x["how"], "spot": x["spot"],
                       "look": x.get("look", {}), "plate_votes": dict(x["plates"])}
                      for i, x in enumerate(tracks) if x.get("last") == t]
    cy = st["cycles"][0] if st["cycles"] else None
    if is_open and cy and cy["closed"] is None and t - cy["opened"] > 180 and t - cy.get("settled", 0) > 60:
        settle_cycle(t, frame, window=max(90, D["departure_window"])); cy["settled"] = t   # door left open
    live["objects"] = dict(counts) | {"vehicles": len(vb)}
    pp = (PARK * [w, h]).astype(np.int32)
    cv2.polylines(out, [pp], True, (90, 200, 160) if is_open else (90, 90, 90), 2)
    lbl = "DOOR OPEN" if is_open else ("DOOR CLOSED" if st["door"]["open"] is not None else "CALIBRATING")
    cv2.rectangle(out, (w - 470, 18), (w - 18, 92), (48, 186, 120) if is_open else (60, 60, 200), -1)
    cv2.putText(out, lbl, (w - 445, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    return out


def worker():
    while True:
        cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            live["up"] = False; g_up.set(0); time.sleep(3); continue
        print("camera connected", flush=True)
        last, t_win, n_win = 0.0, now(), 0
        while True:
            if not cap.grab():
                break
            t = now()
            if t - last < 1.0 / S["detection"]["fps"]:
                continue
            last = t
            ok, frame = cap.retrieve()
            if not ok:
                break
            live["raw"] = frame
            t0 = now()
            try:
                out = step(frame)
            except Exception as e:  # keep the stream alive, show the error in the log
                print("step error:", repr(e), flush=True); out = frame
            dt = now() - t0
            n_win += 1
            if t - t_win >= 5:
                live["fps"] = round(n_win / (t - t_win), 1); t_win, n_win = t, 0
            live.update(up=True, ms=int(dt * 1000))
            live["jpg"] = cv2.imencode(".jpg", cv2.resize(out, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 68])[1].tobytes()
            g_fps.set(live["fps"]); g_up.set(1); h_lat.observe(dt)
        live["up"] = False; g_up.set(0); cap.release(); time.sleep(2)


# ---------------------------------------------------------------- second camera: the driveway
# An outdoor camera outside the garage door. A lighter pipeline than the garage one: no door, no "who is home"
# bookkeeping. Inside the driveway polygon it logs people (with face names when the face is big enough) and
# vehicles, reads plates on each vehicle (registered ones are named; others are logged as text) and keeps one
# event per visit: a car parked on the driveway for hours is one event, not one per minute.
DW_URL = os.environ.get("DRIVEWAY_URL", "")
DW_APPEAR_FILE = f"{DATA}/appearance-driveway.json"
dw_appear = {"refs": {}}   # the driveway camera's own vehicle looks, learned from its plate reads


def load_dw_appearance():
    try:
        dw_appear["refs"] = json.load(open(DW_APPEAR_FILE)).get("refs", {})
    except FileNotFoundError:
        pass
    except Exception as e:
        print("appearance-driveway.json ignored:", e, flush=True)
    print("driveway appearance references:", {k: len(v) for k, v in dw_appear["refs"].items()}, flush=True)
ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
dw = {"jpg": None, "raw": None, "up": False, "fps": 0.0, "ms": 0, "objects": {}, "tracks": [], "gone": [],
      "streak": collections.Counter(), "last_sight": collections.defaultdict(float), "faces": collections.Counter(),
      "face_t": 0.0, "vehicles_now": []}
PLATE_RE = re.compile(r"^[A-Z0-9]{5,8}$")


def dw_enabled():
    return bool(DW_URL) and S.get("driveway", {}).get("enabled", True)


def dw_area(frame):
    a = S["driveway"].get("area") or []
    h, w = frame.shape[:2]
    return (np.array(a, np.float32) * [w, h]).astype(np.int32) if len(a) >= 3 else None


def dw_inside(poly, b):
    return poly is None or cv2.pointPolygonTest(poly, ((b[0] + b[2]) / 2, b[3]), False) >= 0   # feet / tyres on the driveway


def order4(p):
    """TL, TR, BR, BL of four points. A plate is wide, so the two leftmost points are its left edge even when it is
    seen at a steep slant (ordering by x+y breaks there)."""
    p = np.array(p, np.float32).reshape(-1, 2)
    p = p[np.argsort(p[:, 0])]
    l, r = p[:2][np.argsort(p[:2, 1])], p[2:][np.argsort(p[2:, 1])]
    return np.float32([l[0], r[0], r[1], l[1]])


def quad_of(c):
    """Four corners of a blob: the convex hull simplified to 4 points, else its minimum-area rectangle."""
    hull = cv2.convexHull(c)
    per = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.045, 0.06, 0.08):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            return order4(ap)
        if len(ap) < 4:
            break
    return order4(cv2.boxPoints(cv2.minAreaRect(c)))


def plate_candidates(img, box, max_n=5):
    """Bright, plate-shaped quadrilaterals in the lower part of a vehicle box, in frame coordinates, most plate-like first."""
    H, W = img.shape[:2]
    x1, x2 = int(max(0, box[0])), int(min(W, box[2]))
    y1, y2 = int(max(0, box[1] + 0.35 * (box[3] - box[1]))), int(min(H, box[3]))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    A = crop.shape[0] * crop.shape[1]
    found, parts = [], []
    # several brightness cut-offs: bright pavers or sky in the crop push a percentile above an off-white plate
    for thr in sorted({int(max(110, np.percentile(v, 93))), int(max(100, np.percentile(v, 85))), 140}):
        m = ((v >= thr) & (s < 110)).astype(np.uint8) * 255
        for kx in (max(9, crop.shape[1] // 90), max(18, crop.shape[1] // 45)):   # fill letters; join halves split by a logo
            mm = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, max(5, kx * 2 // 3))))
            mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            for c in cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                a = cv2.contourArea(c)
                if not 0.0004 * A < a < 0.06 * A or a < 250:
                    continue
                (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
                lo, hi = sorted((rw, rh))
                fill = a / max(rw * rh, 1)
                if lo >= 5 and fill >= 0.35 and hi / max(lo, 1) <= 6 and a >= 0.0002 * A:
                    parts.append((cv2.boundingRect(c), c))
                if lo < 8 or not 1.3 <= hi / lo <= 5.0 or fill < 0.45:
                    continue
                q = quad_of(c)   # keeps the slant of a plate seen at an angle
                score = fill - 0.15 * abs(np.log((hi / lo) / 2.6))   # foreshortened plates look about 2-4 : 1
                found.append((score, cv2.boundingRect(c), q + np.float32([x1, y1])))
    # a state logo can split the plate into two halves: join neighbours of similar height side by side
    parts = sorted({id(c): (r, c) for r, c in parts}.values(), key=lambda rc: -rc[0][2] * rc[0][3])[:40]   # paver texture makes thousands
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            (ra, ca), (rb, cb) = parts[i], parts[j]
            if ra[0] > rb[0]:
                (ra, ca), (rb, cb) = (rb, cb), (ra, ca)
            gap = rb[0] - (ra[0] + ra[2])
            hmax = max(ra[3], rb[3])
            if not -0.3 * hmax <= gap <= 0.8 * hmax or not 0.4 <= ra[3] / rb[3] <= 2.5:
                continue
            if min(ra[1] + ra[3], rb[1] + rb[3]) - max(ra[1], rb[1]) < 0.2 * hmax:
                continue
            hull = cv2.convexHull(np.vstack([ca, cb]))
            a = cv2.contourArea(hull)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(hull)
            lo, hi = sorted((rw, rh))
            if not 0.0004 * A < a < 0.06 * A or lo < 8 or not 1.3 <= hi / lo <= 5.0:
                continue
            q = quad_of(hull)
            found.append((0.6 - 0.15 * abs(np.log((hi / lo) / 2.6)), cv2.boundingRect(hull), q + np.float32([x1, y1])))
    out = []
    for sc, r, q in sorted(found, key=lambda t: -t[0]):
        if any(_overlap(r, r2) > 0.6 for _, r2, _ in out):
            continue
        out.append((sc, r, q))
    return [q for _, _, q in out[:max_n]]


def _overlap(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1, a[2] * a[3] + b[2] * b[3] - inter)   # IoU: a half plate must not hide the whole one


def warp_plate(img, q, pad=1.15, pad_y=1.7, H=48):
    """Straighten a plate quad to 2:1 (US plates are 12 x 6 in). pad_y is larger because the bright patch misses
    the dark text rows at the top and bottom of the plate."""
    c = q.mean(0)
    ux = ((q[1] + q[2]) - (q[0] + q[3])) / 2; uy = ((q[3] + q[2]) - (q[0] + q[1])) / 2
    qq = np.float32([c - ux * pad / 2 - uy * pad_y / 2, c + ux * pad / 2 - uy * pad_y / 2,
                     c + ux * pad / 2 + uy * pad_y / 2, c - ux * pad / 2 + uy * pad_y / 2])
    M = cv2.getPerspectiveTransform(qq, np.float32([[0, 0], [2 * H, 0], [2 * H, H], [0, H]]))
    return cv2.warpPerspective(img, M, (2 * H, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _rec_text(r):
    """Join the recognizer's pieces: a state logo in the middle splits a plate into two reads."""
    return "".join(x[1] if isinstance(x, (list, tuple)) and len(x) >= 2 and isinstance(x[1], str)
                   else (x[0] if isinstance(x, (list, tuple)) and x and isinstance(x[0], str) else "") for x in (r or []))


def dw_plate(frame, b):
    """Read the plate of one vehicle box (front or rear: this camera sees both). Returns (vehicle id, how, text).
    Every candidate is straightened a few ways and all are read in one batch. Two different halves of the same
    registered plate (say "ABC" and "123") count as a full read."""
    imgs = []
    for q in plate_candidates(frame, b):
        for pad, pad_y, hh in ((1.0, 1.0, 64), (1.08, 1.15, 64), (1.12, 1.3, 48), (1.08, 1.15, 48), (1.15, 1.7, 48), (1.12, 1.3, 64)):
            p = warp_plate(frame, q, pad, pad_y, hh)
            imgs += [p, cv2.cvtColor(CLAHE.apply(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)]
    best, halves = (None, None, None), collections.defaultdict(set)
    for txt, sc in ocr_rec_batch(imgs):
        txt = re.sub(r"[^A-Z0-9]", "", str(txt).upper())
        if len(txt) < 3 or float(sc) < 0.4:
            continue
        vid, how = match_plate(txt)
        if how == "full":
            return vid, how, txt
        if vid:
            halves[vid].add(canon(txt))
            if len({h[:3] for h in halves[vid]}) >= 2:
                return vid, "full", "+".join(sorted(halves[vid]))
            if best[0] is None:
                best = (vid, how, txt)
        elif PLATE_RE.match(txt) and best[2] is None:
            best = (None, None, txt)
    return best


def dw_vname(tr):
    k = tr["id"]
    if k in VEH:
        if tr.get("how") == "appearance":
            return VEH[k]["nickname"] + " (by look)"
        return VEH[k]["nickname"] + (f" ({VEH[k]['plate']})" if VEH[k].get("plate") else "")
    return f"Vehicle with plate {tr['text']}" if tr["text"] else "A vehicle"


def dw_vevent(tr, action, frame, b, t):
    """One driveway vehicle event: approaching, parked, already parked, pulling out, left, identified."""
    C = S["driveway"]
    where = C["name"].lower()
    text = {"approaching": f"{dw_vname(tr)} approaching the {where}", "parked": f"{dw_vname(tr)} parked in the {where}",
            "is_parked": f"{dw_vname(tr)} is parked in the {where}", "pulling_out": f"{dw_vname(tr)} pulling out of the {where}",
            "left": f"{dw_vname(tr)} left the {where}", "identified": f"{dw_vname(tr)} identified in the {where}"}[action]
    sid = snapshot(frame, b) if frame is not None else tr.get("snap")
    tr["snap"] = sid
    k = tr["id"]
    if action != "left":
        with slock:
            st["sightings"].insert(0, {"id": sid, "kind": "vehicle", "count": 1, "time": ts(t, day=True), "t": t, "camera": "driveway",
                                       "name": VEH[k]["nickname"] if k in VEH else (tr["text"] or None), "plate": tr["text"], "action": action})
            del st["sightings"][120:]
    event("vehicle", text, snap=sid, camera="driveway", vehicle=k, plate=tr["text"], action=action)


def dw_motion(tr, t, diag):
    """(moving, direction) over the last 2 s; direction +1 = towards the camera. Moving needs the bottom-centre to
    travel AND the box to stop overlapping where it was: a box re-fitted by headlights, the garage light or someone
    walking past shifts a little but still overlaps itself."""
    h = [x for x in tr["hist"] if t - x[0] <= 2.0]
    if len(h) < 2 or t - h[0][0] < 1.2:
        return False, 0
    dx, dy = h[-1][1] - h[0][1], h[-1][2] - h[0][2]
    travelled = (dx * dx + dy * dy) ** 0.5 > S["driveway"].get("move_fraction", 0.04) * diag
    return travelled and iou(h[0][3], h[-1][3]) < 0.8, (1 if dy > 0 else -1)


def dw_step(frame):
    t = now()
    D, C = S["detection"], S["driveway"]
    poly = dw_area(frame)
    dets = detect(frame)
    out = frame.copy()
    h, w = frame.shape[:2]
    diag = (w * w + h * h) ** 0.5
    lw = max(2, w // 400)
    if D["cats"] != D["dogs"]:   # one species at home: read either as that species (as on the garage camera)
        only = "cat" if D["cats"] else "dog"
        dets = [(only if l in ("cat", "dog") else l, b, s) for l, b, s in dets]
    pkinds = ({"person"} if D["people"] else set()) | ({"cat"} if D["cats"] else set()) | ({"dog"} if D["dogs"] else set())
    pp = merge([(l, b, s) for l, b, s in dets if l in pkinds and dw_inside(poly, b)
                and s >= (D.get("pet_threshold", D["person_threshold"]) if l in ("cat", "dog") else D["person_threshold"])])
    pp, _ = pet_filter(pp, t, "driveway")   # a seat or headrest that never moves is learned as an object, like in the garage
    parked = [tr["box"] for tr in dw["tracks"] if tr.get("state") == "parked"]
    pp = [d for d in pp if not (d[0] == "person" and any(contained(d[1], vb_) > 0.7 for vb_ in parked))]   # a seat in a parked car
    people = [d for d in pp if d[0] == "person"]
    pets = [d for d in pp if d[0] != "person"]
    vb = merge([(l, b, s) for l, b, s in dets if l in ("car", "truck", "bus") and s >= D["vehicle_threshold"]
                and (b[2] - b[0]) * (b[3] - b[1]) > 0.01 * w * h and dw_inside(poly, b)])   # keep big boxes: cars park nose to tail here
    # people: a known face is announced on its first match; the generic "person" event only when no face was named
    if people and t - dw["face_t"] > 8:
        dw["faces"].clear()
    for _, b, sc in people:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL["person"], lw * 2)
        cv2.putText(out, f"person {sc:.2f}", (int(b[0]) + 6, int(b[1]) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COL["person"], 3)
    if people and len(faces["embs"]):
        dw["face_t"] = t
        for _, b, _ in people:
            name, sc, fb = face_id(frame, b)
            if fb is None:
                continue
            col = (60, 220, 120) if name else (200, 200, 200)
            cv2.rectangle(out, (int(fb[0]), int(fb[1])), (int(fb[2]), int(fb[3])), col, lw)
            if not name:
                continue
            cv2.putText(out, f"{name} {sc:.2f}", (int(fb[0]), int(fb[1]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
            dw["faces"][name] += 1
            who["seen"][name] = t
            with slock:
                st["people_seen"][name] = t
            if dw["faces"][name] >= S["faces"].get("min_matches", 1) and t - who["announced"].get(name, 0) > D["person_cooldown"] * 5:
                who["announced"][name] = t   # shared with the garage camera: one announcement per visit
                sid = snapshot(frame, b)
                with slock:
                    st["sightings"].insert(0, {"id": sid, "kind": "person", "count": 1, "time": ts(t, day=True), "t": t,
                                               "camera": "driveway", "name": name, "score": round(sc, 2)})
                c_faces.labels(name).inc()
                event("face", f"{name} is in the {C['name'].lower()}", snap=sid, person=name, camera="driveway", score=round(sc, 2))
    for _, b, sc in pets:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL["cat"], lw * 2)
        cv2.putText(out, f"{_} {sc:.2f}", (int(b[0]) + 6, int(b[1]) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, COL["cat"], 3)
    for lab in ("person", "cat", "dog"):
        group = [d for d in pp if d[0] == lab]
        dw["streak"][lab] = dw["streak"][lab] + 1 if group else 0
        if not group or dw["streak"][lab] < D["min_frames"]:
            continue
        cool = D["pet_cooldown"] if lab != "person" else D["person_cooldown"]
        if t - dw["last_sight"][lab] > cool and not (lab == "person" and dw["faces"]):
            box, dsc = max(((b, s) for _, b, s in group), key=lambda x: (x[0][2] - x[0][0]) * (x[0][3] - x[0][1]))
            vlab, vsc = verify(frame, box, lab, "driveway")
            if vlab is None:
                continue   # nothing there (a seat, a shadow): no sighting
            n = len(group)
            if vlab != lab:
                if t - dw["last_sight"][vlab] <= (D["pet_cooldown"] if vlab != "person" else D["person_cooldown"]):
                    dw["last_sight"][lab] = t
                    continue
                dw["last_sight"][vlab] = t
                lab, n = vlab, 1
            sid = snapshot(frame, box)
            with slock:
                st["sightings"].insert(0, {"id": sid, "kind": lab, "count": n, "time": ts(t, day=True), "t": t, "camera": "driveway",
                                           "box": [round(v) for v in box], "det_score": round(dsc, 2)} | ({"verified": vsc} if vsc else {}))
                del st["sightings"][120:]
            c_seen.labels(lab).inc()
            what = {"person": "Person", "cat": "Cat", "dog": "Dog"}[lab]
            if n > 1:
                what = "People" if lab == "person" else what + "s"
            event("person" if lab == "person" else "pet", f"{n if n > 1 else ''} {what} in the {C['name'].lower()}".strip(),
                  snap=sid, camera="driveway")
        dw["last_sight"][lab] = t
    # vehicles: IoU tracks; a track that vanished recently at the same place is the same (parked) vehicle
    seen_now, quiet = [], t - dw.get("started", t) < 60   # just (re)started: parked vehicles are learned, not announced
    for _, b, sc in vb:
        tr = max(dw["tracks"], key=lambda x: iou(x["box"], b), default=None)
        if tr is None or iou(tr["box"], b) < 0.3:
            old = max(dw["gone"], key=lambda x: iou(x["box"], b), default=None)
            if old is not None and iou(old["box"], b) >= 0.5:
                dw["gone"].remove(old); tr = old
            else:
                tr = {"box": b, "votes": collections.Counter(), "texts": collections.Counter(), "id": None, "text": None, "how": None,
                      "ocr_t": 0.0, "ocr_n": 0, "first": t, "first_box": b, "hist": collections.deque(maxlen=40),
                      "state": None, "still_since": t, "move_since": None, "dir": 0, "named": False}
            dw["tracks"].append(tr)
        if iou(tr["first_box"], b) < 0.6:   # it moved: read the plate again
            tr["first_box"], tr["ocr_n"] = b, 0
        tr.update(box=b, last=t)
        occluded = any(iou(pb, b) > 0.05 or inside(pb, b) for _, pb, _ in people)
        if not occluded:   # someone in front of a parked car re-fits its box: not a move
            tr["hist"].append((t, (b[0] + b[2]) / 2, b[3], b))
        seen_now.append(tr)
        if tr["id"] is None and tr["ocr_n"] < 25 and t - tr["ocr_t"] >= VEH_OCR_INTERVAL:
            tr["ocr_t"] = t; tr["ocr_n"] += 1
            try:
                vid, how, txt = dw_plate(frame, b)
            except Exception as e:
                vid = how = txt = None; print("driveway ocr error:", repr(e), flush=True)
            if txt:
                print(f"driveway plate read: {txt} -> {vid or '-'} ({how or 'unregistered'})", flush=True)
            if vid:
                tr["votes"][vid] += 2 if how == "full" else 1
            elif txt:
                tr["texts"][txt] += 1
            top = tr["votes"].most_common(1)
            if top and top[0][1] >= 2:
                tr["id"], tr["how"] = top[0][0], "plate"; c_plates.labels(tr["id"]).inc()
                for o in dw["tracks"] + dw["gone"]:   # a plate read wins over a name another box got by look
                    if o is not tr and o["id"] == tr["id"]:
                        o["id"], o["how"], o["named"] = None, None, False
        if tr["id"] is None and t - tr.get("emb_t", 0.0) >= 2.0 and tr["ocr_n"] >= 3:
            tr["emb_t"] = t
            try:
                vec = embed(frame, b)
            except Exception as e:
                vec = None; print("driveway embed error:", repr(e), flush=True)
            taken = {o["id"] for o in dw["tracks"] if o is not tr and o["id"]}
            sc = appear_scores(vec, [k for k in VEH if k not in taken], dw_appear) if vec is not None else {}
            if sc:
                best = max(sc, key=sc.get)
                second = max([v for k, v in sc.items() if k != best], default=0.0)
                tr["look"] = {k: round(v, 3) for k, v in sc.items()}
                if sc[best] >= APPEAR_MIN and sc[best] - second >= APPEAR_MARGIN:
                    tr["look_votes"] = tr.get("look_votes", collections.Counter()); tr["look_votes"][best] += 1
                    if tr["look_votes"][best] >= 3:   # three strong looks in a row-ish, like the garage camera
                        tr["id"], tr["how"] = best, "appearance"
            tt = tr["texts"].most_common(1)
            if tt and tt[0][1] >= 2 and not tr["id"]:
                tr["text"] = tt[0][0]
        if tr.get("how") == "plate" and tr.get("learned", 0) < 6 and t - tr.get("learn_t", 0.0) >= 3.0:
            tr["learn_t"] = t   # a plate-confirmed visit teaches this camera the vehicle's look, a few poses per visit
            try:
                if appear_learn(tr["id"], embed(frame, b), "plate", dw_appear, DW_APPEAR_FILE):
                    tr["learned"] = tr.get("learned", 0) + 1
                    print(f"driveway look learned: {tr['id']} ({len(dw_appear['refs'].get(tr['id'], []))} refs)", flush=True)
            except Exception as e:
                print("driveway learn error:", repr(e), flush=True)
        moving, d = dw_motion(tr, t, diag)
        if moving:
            tr["still_since"] = None
            tr["move_since"] = tr["move_since"] or t
            tr["dir"] = d
        else:
            tr["move_since"] = None
            tr["still_since"] = tr["still_since"] or t
        age, park_s = t - tr["first"], C.get("park_seconds", 10)
        if tr["state"] is None:
            if moving and t - tr["move_since"] >= 1.5 and (tr["id"] or tr["text"] or t - tr["move_since"] >= 3):
                tr["state"] = "moving"
                dw_vevent(tr, "approaching" if tr["dir"] > 0 else "pulling_out", frame, b, t); tr["named"] = bool(tr["id"] or tr["text"])
            elif not moving and age >= 4 and not tr["id"] and not tr["text"] and any(
                    o is not tr and o["state"] == "parked" and iou(o["box"], b) > 0.6 for o in dw["tracks"]):
                tr["state"], tr["named"] = "parked", True   # a duplicate box on a vehicle already tracked here: stay quiet
            elif not moving and age >= 4 and (tr["id"] or tr["text"] or age >= 20):
                tr["state"] = "parked"
                if not quiet:
                    dw_vevent(tr, "is_parked", frame, b, t); tr["named"] = bool(tr["id"] or tr["text"])
                else:
                    tr["named"] = True
        elif tr["state"] == "moving" and not moving and t - tr["still_since"] >= park_s:
            tr["state"] = "parked"; dw_vevent(tr, "parked", frame, b, t); tr["named"] = bool(tr["id"] or tr["text"])
        elif tr["state"] == "parked" and moving and t - tr["move_since"] >= 3:
            tr["state"] = "moving"; dw_vevent(tr, "pulling_out", frame, b, t); tr["named"] = bool(tr["id"] or tr["text"])
        elif tr["state"] and not tr["named"] and (tr["id"] or tr["text"]):
            tr["named"] = True; dw_vevent(tr, "identified", frame, b, t)
        label = dw_vname(tr) if (tr["id"] or tr["text"]) else "vehicle  reading..."
        label += {"moving": "  moving", "parked": "  parked"}.get(tr["state"], "")
        col = (48, 186, 120) if tr["id"] else ((0, 200, 255) if not tr["text"] else (90, 160, 255))
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, lw * 2)
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[0]) + 30 + 25 * len(label), int(b[1]) + 54), col, -1)
        cv2.putText(out, label, (int(b[0]) + 12, int(b[1]) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
    for x in dw["tracks"]:
        if x not in seen_now and t - x.get("last", t) >= 6:
            if x["state"] == "moving":   # drove out of view
                dw_vevent(x, "left", None, None, t)
            else:
                dw["gone"].append(x)   # parked and hidden (someone in front of it): same vehicle when it reappears
    dw["tracks"] = [x for x in dw["tracks"] if t - x.get("last", t) < 6]
    dw["gone"] = [x for x in dw["gone"] if t - x.get("last", t) < 900][-20:]
    dw["vehicles_now"] = [{"id": x["id"], "name": VEH[x["id"]]["nickname"] if x["id"] in VEH else None, "plate": x["text"], "state": x["state"],
                           "how": x.get("how"), "look": x.get("look", {}), "plate_votes": dict(x["votes"])}
                          for x in dw["tracks"] if x.get("last") == t]
    dw["objects"] = {"person": len(people), "vehicles": len(vb)}
    if poly is not None:
        cv2.polylines(out, [poly], True, (90, 200, 160), lw)
    return out


def ptz_home(url, cfg, label):
    """Send a pan/tilt camera back to its saved ONVIF preset (Tapo: port 2020, same Camera Account as RTSP).
    cfg["ptz_preset"] is the preset's name as saved in the camera's app (case-insensitive) or its token."""
    m = re.match(r"^\w+://([^:@/]+):([^@/]*)@([^:/]+)", url or "")
    want = str(cfg.get("ptz_preset") or "").strip()
    if not m or not want:
        return
    import base64, hashlib, secrets, urllib.parse
    user, pw, host = urllib.parse.unquote(m.group(1)), urllib.parse.unquote(m.group(2)), m.group(3)
    prof = cfg.get("ptz_profile", "profile_1")

    def call(body):
        nonce = secrets.token_bytes(16)
        created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + pw.encode()).digest()).decode()
        sec = ('<Security xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"><UsernameToken>'
               f'<Username>{user}</Username><Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">{digest}</Password>'
               f'<Nonce>{base64.b64encode(nonce).decode()}</Nonce><Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">{created}</Created>'
               '</UsernameToken></Security>')
        env = f'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Header>{sec}</s:Header><s:Body>{body}</s:Body></s:Envelope>'
        return urllib.request.urlopen(urllib.request.Request(f"http://{host}:2020/onvif/service", env.encode(),
                                                             {"Content-Type": "application/soap+xml"}), timeout=8).read().decode()
    try:
        # presets are looked up by name every time: deleting and re-saving one in the app gives it a new token
        found = re.findall(r'token="([^"]+)".*?<(?:\w+:)?Name>([^<]*)<', call(
            f'<GetPresets xmlns="http://www.onvif.org/ver20/ptz/wsdl"><ProfileToken>{prof}</ProfileToken></GetPresets>'), re.S)
        token = next((t for t, n in found if n.strip().lower() == want.lower()), None) \
            or next((t for t, _ in found if t == want), None)
        if token is None:
            ptz_state[label] = f"no preset named {want!r} (camera has {[n for _, n in found]})"
            print(f"{label} ptz:", ptz_state[label], flush=True); return
        call(f'<GotoPreset xmlns="http://www.onvif.org/ver20/ptz/wsdl"><ProfileToken>{prof}</ProfileToken>'
             f'<PresetToken>{token}</PresetToken></GotoPreset>')
        if ptz_state.get(label) != f"ok {want}":
            print(f"{label} ptz: back to preset {want!r} (token {token})", flush=True)
        ptz_state[label] = f"ok {want}"
    except Exception as e:
        ptz_state[label] = f"error: {e!r}"[:200]
        print(f"{label} ptz preset failed:", repr(e)[:200], flush=True)


ptz_state = {}


def ptz_worker():
    """A pan/tilt camera can be moved from its app, wander on its own or come back from a reboot aimed elsewhere,
    and the door references and areas only fit one view: keep returning each camera to its preset."""
    last = {}
    while True:
        for label, url, cfg, on in (("garage", URL, S.get("camera", {}), True),
                                    ("driveway", DW_URL, S["driveway"], dw_enabled())):
            every = max(60, 60 * float(cfg.get("ptz_return_minutes", 10)))
            if on and cfg.get("ptz_preset") and time.time() - last.get(label, 0) >= every:
                ptz_home(url, cfg, label); last[label] = time.time()
        time.sleep(30)


def dw_worker():
    while True:
        if not dw_enabled():
            dw["up"] = False; time.sleep(5); continue
        cap = cv2.VideoCapture(DW_URL, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            dw["up"] = False; time.sleep(5); continue
        print("driveway camera connected", flush=True)
        dw["started"] = now()
        last, t_win, n_win = 0.0, now(), 0
        while dw_enabled():
            if not cap.grab():
                break
            t = now()
            if t - last < 1.0 / S["driveway"].get("fps", 3):
                continue
            last = t
            ok, frame = cap.retrieve()
            if not ok:
                break
            r = int(S["driveway"].get("rotate", 0)) % 360
            if r in ROT:
                frame = cv2.rotate(frame, ROT[r])
            dw["raw"] = frame
            t0 = now()
            try:
                out = dw_step(frame)
            except Exception as e:
                print("driveway step error:", repr(e), flush=True); out = frame
            dt = now() - t0
            n_win += 1
            if t - t_win >= 5:
                dw["fps"] = round(n_win / (t - t_win), 1); t_win, n_win = t, 0
            dw.update(up=True, ms=int(dt * 1000))
            fh, fw = out.shape[:2]
            k = 1280 / max(fh, fw)
            dw["jpg"] = cv2.imencode(".jpg", cv2.resize(out, (int(fw * k), int(fh * k)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 68])[1].tobytes()
        dw["up"] = False; cap.release(); time.sleep(2)


# ---------------------------------------------------------------- captures ("Capture frame!")
def capture(note="", cam="garage"):
    """Save the current full-resolution frame, the annotated view and what Heimdall knew at that moment."""
    src = dw if cam == "driveway" else live
    raw, ann = src.get("raw"), src.get("jpg")
    if raw is None:
        raise RuntimeError("no camera frame yet")
    t = now()
    cid = datetime.datetime.fromtimestamp(t, TZ).strftime("%Y%m%d-%H%M%S")
    if os.path.exists(f"{CAP_DIR}/{cid}.json"):
        cid += f"-{int(t * 1000) % 1000:03d}"
    cv2.imwrite(f"{CAP_DIR}/{cid}-raw.jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ann:
        open(f"{CAP_DIR}/{cid}.jpg", "wb").write(ann)
    with slock:
        meta = {"id": cid, "t": t, "time": ts(t, day=True), "date": datetime.datetime.fromtimestamp(t, TZ).strftime("%Y-%m-%d"),
                "note": str(note)[:500], "camera": "driveway" if cam == "driveway" else "garage", "resolution": f"{raw.shape[1]}x{raw.shape[0]}",
                "door": {"open": st["door"]["open"], "closed_score": door["closed_score"], "open_score": door["open_score"], "dark": door["dark"]},
                "objects": live.get("objects", {}), "plates": [{"text": i["text"], "vehicle": i["vid"]} for i in plates["items"]] if st["door"]["open"] else [],
                "vehicles_home": [VEH[k]["nickname"] for k in at_home()],
                "people_in_view": [n for n, ts_ in who["seen"].items() if t - ts_ < 4]}
    json.dump(meta, open(f"{CAP_DIR}/{cid}.json", "w"), indent=2)
    for old in sorted(glob.glob(f"{CAP_DIR}/*.json"))[:-S["retention"].get("captures", 500)]:
        for f in glob.glob(old[:-5] + "*"):
            os.remove(f)
    event("capture", f"Frame captured{': ' + meta['note'] if meta['note'] else ''}", capture=cid)
    return meta


def captures(limit=100):
    out = []
    for f in sorted(glob.glob(f"{CAP_DIR}/*.json"), reverse=True)[:limit]:
        try:
            out.append(json.load(open(f)))
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- API
def stats():
    t = now()
    keep = S["retention"]["list_rows"]
    with slock:
        d = st["door"]
        vs = []
        for k, cfg in VEH.items():
            v = st["vehicles"][k]
            vs.append({"id": k, "name": cfg["name"], "short": cfg["nickname"], "year": cfg["year"], "plate": cfg.get("plate"),
                       "color": cfg["color"], "parks": cfg["parks"], "home": v.get("home"),
                       "since": ts(v["since"], day=True) if v.get("since") else None, "for": fmt(t - v["since"]) if v.get("since") else None,
                       "how": v.get("how"), "spot": v.get("spot"), "last_seen": ts(v["last_seen"], day=True) if v.get("last_seen") else None,
                       "in_view": t - vehicles[k]["seen"] < 3})
        nick = lambda k: VEH[k]["nickname"] if k in VEH else None
        cyc = []
        for c in st["cycles"][:keep]:
            cyc.append({"id": c["id"], "close_snap": c.get("close_snap"), "opened": ts(c["opened"], day=True),
                        "closed": ts(c["closed"]) if c["closed"] else None, "open_for": fmt((c["closed"] or t) - c["opened"]),
                        "at_open": [nick(k) for k in c["at_open"] if nick(k)],
                        "at_close": [nick(k) for k in (c["at_close"] or []) if nick(k)] if c["closed"] else None,
                        "changes": [{"vehicle": nick(x["vehicle"]), "change": x["change"], "time": x["time"]} for x in c["changes"] if nick(x["vehicle"])]})
        return {"site": SITE, "version": VERSION, "device": DEVNAME, "detector": "RT-DETR v2 R18", "ocr": "PP-OCR (RapidOCR)", "time": ts(t),
                "verifier": {k: verifier[k] for k in ("state", "checked", "rejected", "relabelled", "timeouts", "ms")}, "ptz": dict(ptz_state),
                "date": datetime.datetime.fromtimestamp(t, TZ).strftime("%A %b %d"),
                "camera": {"up": live["up"], "fps": live["fps"], "ms": live["ms"]},
                "cameras": [{"id": "garage", "name": "Garage", "up": live["up"], "fps": live["fps"], "ms": live["ms"], "objects": live["objects"]}]
                + ([{"id": "driveway", "name": S["driveway"]["name"], "up": dw["up"], "fps": dw["fps"], "ms": dw["ms"], "objects": dw["objects"],
                     "vehicles": dw["vehicles_now"], "appearance": {k: len(v) for k, v in dw_appear["refs"].items()}}] if dw_enabled() else []),
                "door": {"open": d["open"], "since": ts(d["since"], day=True) if d.get("since") else None,
                         "for": fmt(t - d["since"]) if d.get("since") else None, "closed_score": door["closed_score"],
                         "open_score": door["open_score"], "refs": {k: len(v) for k, v in refs.items()}},
                "objects": live["objects"], "vehicles": vs, "cycles": cyc,
                "tracks": [x | {"name": VEH[x["id"]]["nickname"] if x["id"] in VEH else None} for x in live.get("tracks", [])],
                "appearance": {k: len(appear["refs"].get(k, [])) for k in VEH},
                "sightings": [{k: v for k, v in s.items() if k != "t"} for s in st["sightings"][:keep]],
                "events": [{k: v for k, v in e.items() if k != "t"} for e in st["events"][:keep]],
                "people": {"enabled": bool(S["faces"].get("enabled")), "error": faces["error"], "embeddings": len(faces["names"]),
                           "known": [{"name": n, "last_seen": ts(st["people_seen"][n], day=True) if st["people_seen"].get(n) else None,
                                      "in_view": t - who["seen"].get(n, 0) < 4} for n in faces["people"]]},
                "llm": bool(S["summary"].get("llm_url"))}


def summary():
    sm = S["summary"]
    if not sm.get("llm_url"):
        return {"error": "no LLM configured (Settings → Summary)"}
    d = stats()
    facts = {"time": d["date"] + " " + d["time"], "door": d["door"],
             "vehicles": [{k: v[k] for k in ("name", "short", "home", "since", "for", "how")} for v in d["vehicles"]],
             "door_cycles": d["cycles"][:10], "people_and_pets": d["sightings"][:12], "known_people": d["people"]["known"],
             "events": [e["time"] + " " + e["text"] for e in d["events"][:30]]}
    prompt = ("You write a short, friendly summary of a family garage for the homeowner. Use only the facts in the JSON. "
              "Write 4 to 6 bullet points: which vehicles are home now and since when, who came and went today, how often the door "
              "opened, people recognized by name and other people, and pets seen. Plain text, no headings, no markdown bold.\n\n" + json.dumps(facts))
    body = {"model": sm.get("model") or "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": 900, "temperature": 0.3}
    req = urllib.request.Request(sm["llm_url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=180))
        return {"time": ts(), "model": sm.get("model"), "text": r["choices"][0]["message"]["content"].strip()}
    except Exception as e:
        return {"error": str(e)}


def public_settings():
    s = copy.deepcopy(S)
    s["vehicles"] = [{k: v[k] for k in ("id", "nickname", "make", "model", "year", "color", "plate", "parks", "spot")} for v in VEH.values()]
    host = re.sub(r"^\w+://(?:[^@/]*@)?", "", URL).split("/")[0]   # never show camera credentials
    dw_host = re.sub(r"^\w+://(?:[^@/]*@)?", "", DW_URL).split("/")[0] if DW_URL else None
    return {"settings": s, "camera": host, "driveway_camera": dw_host, "event_kinds": EVENT_KINDS, "data_dir": DATA,
            "sources": {"config_file": CONFIG_FILE if os.path.exists(CONFIG_FILE) else None, "saved": os.path.exists(SETTINGS_FILE)}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def jsend(self, code, obj):
        self.send(code, json.dumps(obj, default=float).encode(), "application/json")

    def page(self, name):
        self.send(200, open(os.path.join(HERE, name), "rb").read(), "text/html; charset=utf-8")

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/stats":
            self.jsend(200, stats())
        elif p == "/api/settings":
            self.jsend(200, public_settings())
        elif p == "/frame.jpg":
            jpg = (dw if "cam=driveway" in self.path else live)["jpg"]
            self.send(200, jpg, "image/jpeg") if jpg else self.send(503, b"no frame", "text/plain")
        elif p == "/raw.jpg":  # full-resolution camera frame (calibration, debugging); ?cam=driveway for the outdoor camera
            raw = (dw if "cam=driveway" in self.path else live).get("raw")
            self.send(200, cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), "image/jpeg") if raw is not None else self.send(503, b"no frame", "text/plain")
        elif p == "/api/plates":
            self.jsend(200, {"t": ts(plates["t"]) if plates["t"] else None, "passes": plates["n"], "items": plates["items"]})
        elif p == "/api/captures":
            self.jsend(200, {"captures": captures()})
        elif p.startswith("/captures/"):
            name = os.path.basename(p)
            f = f"{CAP_DIR}/{name}"
            if re.fullmatch(r"[0-9-]+(-raw)?\.(jpg|json)", name) and os.path.exists(f):
                self.send(200, open(f, "rb").read(), "image/jpeg" if name.endswith(".jpg") else "application/json")
            else:
                self.send(404, b"no capture", "text/plain")
        elif p.startswith("/snap/"):
            f = f"{DATA}/snaps/{int(re.sub(r'[^0-9]', '', p[6:]) or 0)}.jpg"
            self.send(200, open(f, "rb").read(), "image/jpeg") if os.path.exists(f) else self.send(404, b"no snapshot", "text/plain")
        elif p in ("/", "/index.html"):
            self.page("index.html")
        elif p in ("/settings", "/settings.html"):
            self.page("settings.html")
        elif p == "/favicon.ico" or p.startswith("/static/"):
            name = "favicon.ico" if p == "/favicon.ico" else os.path.basename(p)
            f = f"{HERE}/static/{name}"
            if re.fullmatch(r"[a-z0-9-]+\.(png|ico)", name) and os.path.exists(f):
                self.send(200, open(f, "rb").read(), "image/x-icon" if name.endswith(".ico") else "image/png")
            else:
                self.send(404, b"not found", "text/plain")
        elif p == "/healthz":
            self.send(200, b"ok", "text/plain")
        else:
            self.send(404, b"not found", "text/plain")

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_POST(self):
        p = self.path.split("?")[0]
        if p == "/api/settings":
            try:
                new = deep_merge(DEFAULTS, self.body())
                validate(new)
                for i, v in enumerate(new["vehicles"]):
                    normalize_vehicle(v, i)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self.jsend(400, {"ok": False, "error": str(e)})
            tmp = SETTINGS_FILE + ".tmp"
            json.dump(new, open(tmp, "w"), indent=2); os.replace(tmp, SETTINGS_FILE)
            area_changed = new["areas"]["door"] != S["areas"]["door"]
            faces_changed = new["faces"] != S["faces"]
            with slock:
                apply_settings(load_settings())
            if area_changed:   # references were computed for the old door area
                load_refs(); door["votes"].clear()
            if faces_changed:
                threading.Thread(target=load_faces, daemon=True).start()
            print("settings saved", flush=True)
            self.jsend(200, {"ok": True} | public_settings())
        elif p == "/api/settings/reset":
            if os.path.exists(SETTINGS_FILE):
                os.replace(SETTINGS_FILE, SETTINGS_FILE + f".{int(now())}.bak")
            with slock:
                apply_settings(load_settings())
            load_refs(); threading.Thread(target=load_faces, daemon=True).start()
            self.jsend(200, {"ok": True} | public_settings())
        elif p == "/api/capture":
            try:
                b = self.body() or {}
                self.jsend(200, {"ok": True, "capture": capture(b.get("note", ""), b.get("camera", "garage"))})
            except (RuntimeError, json.JSONDecodeError) as e:
                self.jsend(503, {"ok": False, "error": str(e)})
        elif p == "/api/captures/note":
            b = self.body() or {}
            cid, f = str(b.get("id", "")), None
            if re.fullmatch(r"[0-9-]+", cid) and os.path.exists(f := f"{CAP_DIR}/{cid}.json"):
                meta = json.load(open(f)); meta["note"] = str(b.get("note", ""))[:500]
                json.dump(meta, open(f, "w"), indent=2)
                with slock:
                    for e in st["events"]:
                        if e.get("capture") == cid:
                            e["text"] = f"Frame captured: {meta['note']}" if meta["note"] else "Frame captured"
                self.jsend(200, {"ok": True, "capture": meta})
            else:
                self.jsend(404, {"ok": False, "error": "no such capture"})
        elif p == "/api/captures/delete":
            cid = str((self.body() or {}).get("id", ""))
            if not re.fullmatch(r"[0-9-]+", cid):
                return self.jsend(400, {"ok": False, "error": "bad id"})
            for f in glob.glob(f"{CAP_DIR}/{cid}.*") + glob.glob(f"{CAP_DIR}/{cid}-raw.jpg"):
                os.remove(f)
            self.jsend(200, {"ok": True})
        elif p == "/api/vehicles/label":
            # "This is <vehicle>" for a vehicle in view: names the track now and teaches its look
            b = self.body() or {}
            vid, box = b.get("vehicle"), b.get("box")
            raw = live.get("raw")
            if vid not in VEH or raw is None:
                return self.jsend(400, {"ok": False, "error": "unknown vehicle or no live frame"})
            with slock:
                cur = [x for x in tracks if t_recent(x)]
                tr = (max(cur, key=lambda x: iou(x["box"], box), default=None) if isinstance(box, list) and len(box) == 4
                      else (cur[0] if len(cur) == 1 else None))
                if tr is None:
                    return self.jsend(400, {"ok": False, "error": "say which vehicle box (more than one in view)"})
                for x in tracks:
                    if x is not tr and x["id"] == vid:
                        x["id"], x["how"] = None, None   # it can't be in two places
                tr["id"], tr["how"] = vid, "appearance"
            learned = appear_learn(vid, embed(raw, tr["box"]), "manual")
            print(f"labelled {vid} at {[round(v) for v in tr['box']]} (learned={learned})", flush=True)
            self.jsend(200, {"ok": True, "vehicle": vid, "learned": learned, "references": len(appear["refs"].get(vid, []))})
        elif p == "/api/appearance/learn":
            # teach a vehicle's look from a captured frame: {"capture", "box": [x1,y1,x2,y2] in full-res pixels, "vehicle"}
            # "dry_run": true only returns the current scores (how the box would be named today)
            b = self.body() or {}
            cid, box, vid = str(b.get("capture", "")), b.get("box"), b.get("vehicle")
            f = f"{CAP_DIR}/{cid}-raw.jpg"
            if not re.fullmatch(r"[0-9-]+", cid) or not os.path.exists(f) or not (isinstance(box, list) and len(box) == 4):
                return self.jsend(400, {"ok": False, "error": "need an existing capture id and a box"})
            try:   # a driveway capture teaches the driveway camera's own references
                cam = json.load(open(f"{CAP_DIR}/{cid}.json")).get("camera", "garage")
            except Exception:
                cam = "garage"
            store, path = (dw_appear, DW_APPEAR_FILE) if cam == "driveway" else (appear, APPEAR_FILE)
            vec = embed(cv2.imread(f), [float(v) for v in box])
            if vec is None:
                return self.jsend(400, {"ok": False, "error": "box too small"})
            scores = {k: round(v, 3) for k, v in sorted(appear_scores(vec, None, store).items(), key=lambda kv: -kv[1])}
            learned = False
            if not b.get("dry_run"):
                if vid not in VEH:
                    return self.jsend(400, {"ok": False, "error": "unknown vehicle", "scores": scores})
                learned = appear_learn(vid, vec, "capture", store, path)
            self.jsend(200, {"ok": True, "camera": cam, "scores_before": scores, "learned": learned,
                             "references": {k: len(v) for k, v in store["refs"].items()}})
        elif p == "/api/appearance/clear":
            vid = (self.body() or {}).get("vehicle")
            if vid:
                appear["refs"].pop(vid, None)
            else:
                appear["refs"] = {}
            save_appearance()
            self.jsend(200, {"ok": True, "references": {k: len(v) for k, v in appear["refs"].items()}})
        elif p == "/api/pets/ignore":
            body = self.body() or {}
            b, cam, sg = body.get("box"), body.get("camera") or "garage", body.get("sighting")
            with slock:
                if sg is not None:   # "wrong" on a sighting: ignore its spot on its camera and remove it from the list
                    x = next((x for x in st["sightings"] if str(x["id"]) == str(sg)), None)
                    if x is None or not x.get("box"):
                        self.jsend(404, {"error": "no such sighting with a box"}); return
                    b, cam = x["box"], x.get("camera", "garage")
                    st["sightings"].remove(x)
                boxes = [b] if isinstance(b, list) and len(b) == 4 else list(live.get("pets_now", []))
                for bx in boxes:
                    st.setdefault("static_pets", []).append({"box": [round(float(v)) for v in bx], "since": ts(now(), day=True), "how": "manual", "camera": cam})
            save()
            self.jsend(200, {"ok": True, "ignored": len(boxes), "camera": cam, "static_pets": st["static_pets"]})
        elif p == "/api/sightings/delete":
            sg = (self.body() or {}).get("id")
            with slock:
                n = len(st["sightings"])
                st["sightings"] = [x for x in st["sightings"] if str(x["id"]) != str(sg)]
                gone = n - len(st["sightings"])
            save()
            self.jsend(200 if gone else 404, {"ok": bool(gone)})
        elif p == "/api/pets/clear":
            with slock:
                st["static_pets"] = []
            save()
            self.jsend(200, {"ok": True})
        elif p == "/api/faces/reload":
            load_faces()
            self.jsend(200, {"ok": not faces["error"], "error": faces["error"], "people": faces["people"], "embeddings": len(faces["names"])})
        elif p == "/api/summary":
            self.jsend(200, summary())
        elif p == "/api/webhook/test":
            if not S["notifications"].get("webhook_url"):
                return self.jsend(400, {"ok": False, "error": "no webhook URL saved"})
            notify({"t": now(), "time": ts(day=True), "kind": (S["notifications"]["events"] or ["door"])[0], "text": "Test notification from Garage Heimdall", "snap": None})
            self.jsend(200, {"ok": True})
        elif p in ("/api/door/open", "/api/door/closed"):  # calibration: label the current frame
            lab = p.rsplit("/", 1)[1]
            raw = live.get("raw")
            if raw is None:
                return self.jsend(503, {"ok": False, "error": "no frame"})
            f = door_feat(raw)
            cs, os_ = score(f, "closed"), score(f, "open")
            if "force" not in self.path and ((lab == "open" and cs >= 0.7) or (lab == "closed" and os_ >= 0.7)):
                return self.jsend(409, {"ok": False, "error": f"this frame looks {'closed' if lab == 'open' else 'open'} (match {max(cs, os_):.2f}); not saved"})
            add_ref(lab, raw)
            door["votes"].clear()
            self.jsend(200, {"ok": True, "refs": {k: len(v) for k, v in refs.items()}})
        else:
            self.send(404, b"not found", "text/plain")


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, lambda *a: (save(), os._exit(0)))   # PID 1 in a container: exit cleanly on stop
    apply_settings(load_settings())
    load_refs()
    load_appearance()
    load_dw_appearance()
    for k in VEH:
        g_home.labels(k).set(int(bool(st["vehicles"][k].get("home"))))
    print(f"Garage Heimdall {VERSION} '{SITE}': RT-DETR on {DEVNAME}, vehicles {list(VEH)}", flush=True)
    detect(np.zeros((720, 1280, 3), np.uint8)); ocr(np.zeros((64, 256, 3), np.uint8))
    start_http_server(9100)
    threading.Thread(target=verifier_load, daemon=True).start()   # sightings use the detector alone until it is ready
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=ocr_worker, daemon=True).start()
    threading.Thread(target=dw_worker, daemon=True).start()
    threading.Thread(target=ptz_worker, daemon=True).start()
    threading.Thread(target=faces_worker, daemon=True).start()
    ThreadingHTTPServer(("", 8080), H).serve_forever()
