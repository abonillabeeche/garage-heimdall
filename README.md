# Garage Heimdall

A garage watcher for a single IP camera, running on your own edge box. It keeps track of:

- **The garage door:** open or closed, when, and for how long.
- **Vehicles:** which household vehicles are home, identified by **licence plate**, or by their **learned look** when no plate is in view (parked nose-in, or facing the camera).
- **Door cycles:** who was home when the door opened and when it closed, and who arrived or left in between.
- **People and pets:** person, cat and dog sightings with snapshots. Optional **face recognition** against a Qdrant collection, for example the people a Reachy Mini robot has enrolled.
- **A daily summary** written by any OpenAI-compatible LLM. Optional.
- **Webhook notifications** for the events you pick: Home Assistant, ntfy, n8n, or a Reachy Mini robot that says them out loud. Optional.
- **📸 Capture frame!** One click saves the current frame at full resolution, plus the annotated view and what Heimdall knew at that moment (door state, objects, vehicles home, people in view) and an optional note, so you can review it later.

Everything runs locally: video, plates and faces never leave the box. It has a dark web dashboard, a settings page and Prometheus metrics.

```
 RTSP camera ──► heimdall.py ──► web UI :8080  (dashboard, settings, snapshots, JSON API)
 (inside the     │  RT-DETR v2 (GPU)     people / pets / vehicles
  garage,        │  PP-OCR (RapidOCR)    plate text in the parking area
  facing the     │  edge-map matching    door open / closed vs. labelled references
  door)          │  YuNet + SFace        faces ──► Qdrant (optional, read-only)
                 ├─► LLM (optional)      "Summarize today"
                 ├─► webhook (optional)  arrival / departure / face / … as JSON
                 └─► :9100/metrics       Prometheus
```

## How it works (short)

| What | How |
|---|---|
| Door state | The door area is compared with labelled reference frames (edge-map similarity), with ~2.5 s of hysteresis. Dark frames (lights going off, the camera switching to infrared) count as "uncertain". Closed references are learned automatically; **open references only come from the calibration buttons**, because an open door can look like anything. |
| Vehicles | Only while the door is open: RT-DETR finds vehicle boxes in the parking area (class-agnostic, since big EVs flip between car, truck and bus). A background loop finds text boxes in the whole parking area, zooms in and runs OCR; vehicles still without a plate read get a second pass on their own crop every 1.5 s, with a contrast boost (CLAHE) and a plain retry, which catches small or far plates such as a truck parked out on the driveway. A read matches a vehicle if the whole plate is right except one wrong, missing or extra character (O/0/Q/D, 1/I, 8/B, a state logo read as a letter …), or a 3-character half is unique among your plates. It must be read on at least 2 frames. A vehicle **with no plate in view** (nose-in, or simply facing the camera: many states have no front plate) is named by its **learned look**, see [Vehicle appearance](#vehicle-appearance). A vehicle keeps its name and plate votes when its box jumps (someone walking past). |
| Nose-in vehicles | A vehicle whose plate the camera can't see is identified by appearance: in view for 6+ s, 10+ OCR passes, and no plate-like text (3+ letters/digits) on it. An unreadable plate still shows up as text, so a back-in vehicle at night isn't mistaken for it. Its usual spot breaks ties. |
| Home / away | Settled per door cycle. A vehicle seen while the door is open is home. When the door closes, a home vehicle not seen in the last *departure window* seconds has left, unless something still occupies its spot. No away decisions are made during a cycle where the door still looked closed. |
| People and pets | Person, cat and dog boxes anywhere in the frame. One label per object, at least *N* consecutive frames, and a cooldown per kind. With only cats (or only dogs) enabled, the detector's cat/dog mix-ups are read as your species. A pet box that keeps coming back to the exact same place (a fan, a bag: 15+ detections over 45 s, `STATIC_PET_SECONDS`, gaps of up to 2 minutes allowed since the detector flickers) is ignored as an object for 6 hours, so a napping cat isn't ignored for good. The same goes for a person box that stays near pixel-identical for 120 s (`STATIC_PERSON_SECONDS`), such as a seat headrest; a real person standing still moves enough not to trigger it. **Not a person/pet** on the dashboard ignores a spot at once and permanently; **✕** on a sighting does the same for that sighting's spot and camera, and removes it. On the driveway, a person box mostly inside a parked vehicle (a seat) is dropped. A cat box on a person seen in the last 10 s (hair, a hood) is dropped. Pets have their own score threshold (`detection.pet_threshold`). **Verifier:** before a person or pet sighting is logged, SigLIP 2 (zero-shot) looks at the snapshot crop and can drop it (a seat, bushes, leaf shadows) or swap person and pet; if it isn't ready or takes longer than `verifier.timeout_ms` (2 s), the detector's label is used, so nothing is held back. Checked sightings show ✓. Pets listed under `pets` get a best-guess name in colour frames from their white markings (no name when too close to call, `PET_WHITE_MARGIN`). |
| Faces | YuNet finds the face in the upper part of a person box, SFace embeds it, and cosine similarity against the Qdrant vectors gives a match. A name needs 2 matching frames in one visit. |

More detail: [docs/architecture.md](docs/architecture.md).

## Requirements

**Hardware**
- An edge box with a GPU is recommended. Tested on an **AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S, gfx1151)** with ROCm: RT-DETR takes about 28 ms per frame there, which leaves room for 5 fps plus OCR and faces. NVIDIA CUDA works with the CUDA build. CPU-only works at a lower frame rate.
- About 8 GB RAM for the container and 5 GB disk for state and snapshots.

**Camera**
- Any camera with an **RTSP** stream. The main (HD) stream is used for plates. Tested with a **TP-Link Tapo C210** (2304×1296, H.264); see [docs/camera-tapo-c210.md](docs/camera-tapo-c210.md).
- Mount it **inside the garage looking out through the door**, so that with the door open the vehicles' rear plates (back-in parking) face the camera.
- Optional **second camera outside**, on the driveway: people, faces, vehicles and plates in a polygon you draw; see [docs/camera-driveway.md](docs/camera-driveway.md).

**Software dependencies**

| Component | Version | License | Used for |
|---|---|---|---|
| SUSE BCI Python base image | 3.13 | SUSE BCI EULA (freely redistributable) | container base |
| PyTorch + torchvision | 2.11 / 0.26 (ROCm 7.13, CUDA or CPU wheels) | BSD-3 | running RT-DETR |
| 🤗 Transformers | 5.25 (tested) | Apache-2.0 | RT-DETR v2 loader / post-processing |
| RT-DETR v2 R18 weights (`PekingU/rtdetr_v2_r18vd`) | – | Apache-2.0 | vehicles, people, pets (COCO) |
| RapidOCR (`rapidocr-onnxruntime`) + PP-OCR models | 1.2.3 (newer releases need Python < 3.13) | Apache-2.0 | plate text detection and recognition |
| ONNX Runtime | 1.32 | MIT | OCR inference |
| OpenCV (`opencv-python-headless`) | 5.1 (tested; ≥ 4.10 has the face APIs) | Apache-2.0 | RTSP decode, image ops, YuNet/SFace runtime |
| YuNet face detector (OpenCV Zoo) | 2023mar | MIT | face detection |
| SFace face recogniser (OpenCV Zoo) | 2021dec | Apache-2.0 | 128-D face embeddings |
| prometheus-client | 0.26 | Apache-2.0 | `/metrics` |
| NumPy, Pillow, tzdata | – | BSD / HPND / Apache-2.0 | – |

The models are baked into the image at build time, so the container runs offline.

**Optional services**
- **Qdrant** (any version with the REST API) holding face embeddings: 128-D cosine vectors with a `name` payload. Only read, never written.
- **OpenAI-compatible LLM endpoint** (vLLM, llama.cpp server, Ollama, LiteLLM …) for "Summarize today".
- **Kubernetes** (K3s, RKE2 …) with the AMD or NVIDIA device plugin for GPU scheduling. Podman or Docker alone also works.

## Quick start

### Build the image

```bash
# AMD ROCm (Strix Halo / gfx1151): use the AMD wheel index for your GPU family
podman build --build-arg TORCH_INDEX=https://repo.amd.com/rocm/whl/gfx1151/ --build-arg EXTRA_PKGS=gcc-c++ -t garage-heimdall:rocm .
# NVIDIA
podman build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t garage-heimdall:cuda .
# CPU
podman build -t garage-heimdall:cpu .
```

### Run with Podman

```bash
mkdir -p ~/heimdall-data
cp config/heimdall.example.json config/heimdall.json     # edit vehicles, or use the Settings page later
# AMD GPU shown; for NVIDIA replace the two --device flags with: --device nvidia.com/gpu=all
podman run -d --name heimdall -p 8080:8080 -p 9100:9100 \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  -e CAMERA_URL='rtsp://USER:PASS@CAMERA_IP:554/stream1' \
  -v ~/heimdall-data:/data:Z -v $PWD/config:/config:ro,Z \
  garage-heimdall:rocm
```

Open `http://<host>:8080`.

### Run on Kubernetes

```bash
cp config/heimdall.example.json config/heimdall.json     # your vehicles (git-ignored)
kubectl create namespace garage
kubectl -n garage create secret generic garage-camera --from-literal=url='rtsp://USER:PASS@CAMERA_IP:554/stream1'
kubectl apply -k deploy/kubernetes                       # set the image in deployment.yaml / kustomization.yaml first
```

The UI is on NodePort **30808**. For a single node without a registry, build with Podman on the node and import the image into containerd:

```bash
podman save garage-heimdall:rocm | sudo ctr --address /run/k3s/containerd/containerd.sock -n k8s.io images import -
```

A complete worked example of a real install (single-node RKE2 on an AMD Strix Halo box, local image, host-folder data, faces from a Reachy robot's Qdrant, summaries from a local LLM) is in [deploy/examples/rke2-single-node-amd](deploy/examples/rke2-single-node-amd).

### First-time setup (5 minutes)

1. **Settings → Vehicles:** add each vehicle with nickname, make, model, year, plate, whether it **backs in** or **parks nose-in**, its usual spot and a colour.
2. **Settings → Camera areas:** with a live frame shown, drag a rectangle around the **door opening** and one around the **parking area**. Then name the spots, left to right.
3. **Calibrate the door.** On the main page, with the door **closed**, press **This frame is CLOSED**. When it's **open**, press **This frame is OPEN**. Repeat once at night or with the lights off. Details: [docs/calibration.md](docs/calibration.md).
4. *(Optional)* **Settings → Face recognition / Summary / Notifications.**

## Configuration

Settings come from three layers, each overriding the previous one:
1. Built-in defaults.
2. A JSON config file (`HEIMDALL_CONFIG`, default `/config/heimdall.json`). See [config/heimdall.example.json](config/heimdall.example.json).
3. Settings saved from the **Settings page**, stored in `DATA_DIR/settings.json` and applied live with no restart.

"Reset to config file" on the Settings page drops layer 3 and keeps a `.bak` copy.

| Section | Keys | Meaning |
|---|---|---|
| `site` | `name`, `timezone` | header title, IANA timezone for all timestamps |
| `vehicles[]` | `nickname`, `year`, `make`, `model`, `plate`, `parks` (`back-in`/`nose-in`), `spot`, `color` | the household vehicles; `plate` may be `null` |
| `areas` | `door`, `parking` (`[x1,y1,x2,y2]` fractions of the frame), `spots` (names, left to right) | where to look |
| `pets[]` | `name`, `species` (`cat`/`dog`), `white_markings` (`true`/`false`), optional `coat` (`orange`) | optional; names a pet sighting ("Cat seen (probably Whiskers)") in colour frames. A pet with `coat: orange` is named when the box is mostly orange fur (`PET_ORANGE_RATIO`, 0.12); among the others, one pet with white markings and one without are told apart by the white-fur share (`PET_WHITE_RATIO`, 0.12) |
| `detection` | `fps`, `people`, `cats`, `dogs`, `person_threshold`, `vehicle_threshold`, `person_cooldown`, `pet_cooldown`, `min_frames`, `departure_window` | sensitivity and timing |
| `faces` | `enabled`, `qdrant_url`, `collection`, `threshold` (cosine, default 0.40), `min_face_px`, `aliases` (`{"enrolled": "shown"}`), `refresh_seconds` | face recognition |
| `summary` | `llm_url` (…/v1), `model` | daily summary |
| `notifications` | `webhook_url`, `public_url`, `events` (`door`, `arrival`, `departure`, `absent`, `person`, `pet`, `face`) | webhook |
| `retention` | `list_rows`, `events`, `snapshots`, `captures` | how much history to keep (captures default to 500) |

**Environment variables**

| Variable | Default | Meaning |
|---|---|---|
| `CAMERA_URL` | – | RTSP URL including credentials (keep it in a Secret). Never shown in the UI. |
| `DRIVEWAY_URL` | – | Optional second, outdoor camera (driveway). See [docs/camera-driveway.md](docs/camera-driveway.md). |
| `DATA_DIR` | `/data` | state, snapshots, door references, saved settings |
| `HEIMDALL_CONFIG` | `/config/heimdall.json` | optional config file |
| `QDRANT_URL`, `LLM_URL`, `LLM_MODEL` | – | defaults for the faces and summary settings |
| `MODEL_PATH`, `FACE_MODELS` | `/models/…` | model locations (baked into the image) |
| `DOOR_VOTES` | `12` | frames that must agree before the door state flips |
| `NOPLATE_FRAMES`, `NOPLATE_OCR` | `30`, `10` | evidence (frames, OCR passes without text) before a vehicle with no plate in view can be named by elimination |
| `APPEAR_MIN`, `APPEAR_MARGIN`, `APPEAR_REFS`, `APPEAR_EVERY` | `0.86`, `0.04`, `40`, `1.0` | naming by look: minimum score, lead over the next vehicle, references kept per vehicle, seconds between embeddings of one vehicle |
| `STATIC_PET_SECONDS`, `STATIC_PERSON_SECONDS` | `45`, `120` | a pet / person box that stays put this long is ignored as an object (for 6 h) |
| `VERIFIER_PATH` | `/models/siglip2-so400m-patch14-384` | SigLIP 2 model for the sighting verifier (`verifier.enabled: false` turns it off) |
| `PET_WHITE_MARGIN` | `0.04` | no pet name when the white-fur share is this close to `PET_WHITE_RATIO` |
| `PET_WHITE_RATIO` | `0.12` | white-fur share above which a pet is the one with white markings |
| `OCR_THREADS` | `4` | CPU threads for plate OCR (onnxruntime would otherwise take every core) |
| `OCR_INTERVAL`, `VEH_OCR_INTERVAL` | `0.7`, `1.5` | seconds between plate OCR passes, and between per-vehicle passes, while the door is open |

## Vehicle appearance

Plates name a vehicle from behind. From the front (no front plate in many states) Heimdall uses each vehicle's **look**: an embedding from the detector's own backbone (RT-DETR, mean-pooled) of a grey, contrast-normalised crop, so daylight colour and night infrared compare. Each vehicle keeps up to `APPEAR_REFS` (40) reference looks in `DATA_DIR/appearance.json`, learned three ways:

- **Automatically:** once per visit, when a vehicle is named by its plate.
- **"This is …"** under **In view now** on the dashboard: names a vehicle in view right now and keeps its look. Use it once in daylight and once at night for a vehicle that is always seen from the front.
- **From a captured frame:** `POST /api/appearance/learn` with `{"capture", "box": [x1,y1,x2,y2], "vehicle"}` (full-resolution pixels). `"dry_run": true` only returns the scores.

A vehicle in view is named by look when its best score reaches `APPEAR_MIN` (0.86) **and** beats every other candidate by `APPEAR_MARGIN` (0.04), and only once every vehicle that could be in view has references (a vehicle never seen can't be ruled out). A vehicle already home keeps its spot unless its look clearly says otherwise. Without references, a vehicle with no plate in view is named by elimination only when it is the one registered vehicle not in view. Similar body styles (two pickups) can score close, so a plate still decides between them. **In view now** shows the scores (`looks like: …`).

## Captured frames

Press **📸 Capture frame!** on the live view (or `POST /api/capture`) to keep a frame for later. The frame is grabbed the moment you click; the note prompt comes after, so a cat walking away isn't missed. Use it for a missed plate, a wrong door state, a new pet. Each capture is stored in `DATA_DIR/captures/` as three files named after the local time, e.g. `20261207-220132`:

- `<id>-raw.jpg`: the full-resolution camera frame (2304×1296 on a Tapo C210), useful for re-running OCR or detection offline;
- `<id>.jpg`: the annotated 1280×720 view as the dashboard showed it;
- `<id>.json`: time, your note, door state and match scores, object counts, plates read (door open only), vehicles home, people recognised in view.

The dashboard lists them under **Captured frames** with links to the full image and the details; ✕ deletes one. A `capture` event is logged (and can be sent as a webhook). The oldest captures are pruned beyond `retention.captures`.

## Web UI and API

- `/`: the dashboard (live view, door, vehicles, summary, door cycles, people & pets, events, captured frames). Click any thumbnail to zoom; Esc or a click closes it.
- `/settings`: the settings page.
- `GET /api/stats`: everything the dashboard shows, as JSON.
- `GET/POST /api/settings`, `POST /api/settings/reset`: read or save settings (validated; errors come back as `400` with a message).
- `POST /api/vehicles/label` with `{"vehicle", "box"}`: "This is …" for a vehicle in view (box optional when only one is in view). `POST /api/appearance/learn` (see [Vehicle appearance](#vehicle-appearance)); `POST /api/appearance/clear` with `{"vehicle"}` (or `{}` for all) forgets learned looks.
- `POST /api/door/open|closed`: label the current frame. It's refused when the frame clearly shows the opposite; add `?force=1` to override.
- `POST /api/faces/reload`, `POST /api/summary`, `POST /api/webhook/test`.
- `POST /api/capture` with `{"note": "..."}`: save the current frame. `GET /api/captures` lists them (newest first, with metadata); `POST /api/captures/note` with `{"id", "note"}` sets the note; `POST /api/captures/delete` with `{"id": "..."}` removes one.
- `POST /api/pets/ignore` (optionally `{"box": [x1, y1, x2, y2]}` in full-resolution pixels): ignore the person and pet boxes on the live view now, as objects. `POST /api/pets/clear` forgets all ignored spots.
- `GET /captures/<id>-raw.jpg` (full resolution), `GET /captures/<id>.jpg` (annotated view), `GET /captures/<id>.json` (metadata).
- `GET /frame.jpg` (annotated, 1280×720), `GET /raw.jpg` (full resolution), `GET /snap/<id>.jpg`, `GET /api/plates` (latest OCR pass), `GET /healthz`.

**Webhook payload**

```json
{"source": "garage-heimdall", "site": "Garage", "time": "Tue 07:42:10", "kind": "departure",
 "text": "Pickup left after 11h 05m at home", "vehicle": "pickup", "snap": 812,
 "snapshot_url": "http://garage.local:30808/snap/812.jpg"}
```

**Spoken announcements:** point the webhook at the [Reachy announcer](https://github.com/abonillabeeche/reachy-mini-selfhosted-realtime/tree/main/robot/announcer) and a Reachy Mini robot says the events out loud ("The garage door is opening.", "There is a cat in the garage."), using local Kokoro TTS. It has cooldowns, quiet hours and mute.

**Prometheus metrics (`:9100`)**
- `garage_door_open`, `garage_door_closed_score`, `garage_door_cycles_total`
- `garage_vehicle_home{vehicle}`, `garage_vehicle_arrivals_total`, `garage_vehicle_departures_total`, `garage_plate_reads_total`
- `garage_sightings_total{kind}`, `garage_faces_recognized_total{person}`
- `garage_detector_fps`, `garage_inference_seconds`, `garage_camera_up`, `garage_model_info`

## Resource usage (measured)

Measured over 60 s on the reference box (AMD Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory), with a Tapo C210 main stream (2304×1296), 5 fps analysis, face recognition on and one dashboard open:

| Resource | Usage | Notes |
|---|---|---|
| CPU | **~0.4 cores** door closed, **~0.85 cores** door open (of 32) | decoding and face embeddings; plate OCR (ONNX Runtime on CPU, capped at `OCR_THREADS`) runs only while the door is open |
| RAM | **~3.5–4.3 GiB** | PyTorch/ROCm runtime + models; steady, no growth over hours |
| GPU | **~6 % busy** | RT-DETR v2 R18, ~28 ms per frame |
| Network in | **~1.4 Mbit/s** (~15 GB/day) | the camera's RTSP stream (VBR: ~1.1 Mbit/s for a static night scene, more with daytime motion) |
| Network out | **~5 Mbit/s per open dashboard**, ~0 when nobody watches | the live view polls ~6 JPEG frames/s (~100 KB each); the rest is a 1 s JSON poll |
| Disk | a few MB | snapshots are ~60 KB each, capped by `retention.snapshots` (800 ≈ 50 MB); `state.json` stays small; each captured frame is ~0.6 MB (full-res + annotated), capped by `retention.captures` |
| LLM | only on "Summarize today" | one request, ~16 s with gpt-oss-120b on llama.cpp on the same box; nothing runs in the background |

On a Wi-Fi camera, the RTSP stream is the main constant load on the network. The dashboard's live view only costs bandwidth while a browser tab is open.

## Privacy

Video, plates, faces and snapshots stay on the box, in `DATA_DIR`. Face recognition only **reads** embeddings from your own Qdrant. The summary sends the event log text (no images) to the LLM endpoint you configure, so use a local one. The camera password lives only in `CAMERA_URL`. Don't commit `config/heimdall.json` (it's git-ignored) if it holds real plates.

## Limitations

- One camera per instance. Most consumer cameras allow only **one HD RTSP session**, so a second viewer of `stream1` is refused while Heimdall is connected.
- Plate reading at night depends on the plate being ~60+ px wide in the frame. A unique 3-character half is enough to identify a vehicle that's already registered; unknown plates are not tracked.
- Vehicles seen from the front are told apart by look once each has references; similar body styles (two pickups) can score close, and then only a plate decides.
- Face recognition works best within a few metres of the camera (faces ≥ ~40 px wide). It works in infrared too.
- Pet names are a best guess from colour (white markings or not) and only in daylight colour frames; small or far pets (a tail at the edge of the door) may not be detected at all.

## Repository layout

```
app/heimdall.py          the application (single file: pipeline, state, API)
app/index.html           dashboard
app/settings.html        settings page
app/static/              icon set (favicon, tab and header logo, apple-touch icon)
app/requirements.txt     pinned Python dependencies (PyTorch installed separately)
Containerfile            SUSE BCI Python image, ROCm / CUDA / CPU via build args
config/                  example config (copy to heimdall.json for a real install)
deploy/kubernetes/       namespace, Deployment + PVC, Service (NodePort 30808), kustomization, Secret example
deploy/examples/         worked examples of real installs (rke2-single-node-amd: Strix Halo, RKE2, no registry)
docs/                    architecture, calibration, camera notes, faces, troubleshooting
tools/                   offline test scripts (door similarity, OCR, detector) for tuning on saved frames
tools/icon/              script that builds the icon set from the Harvey mascot
LICENSE                  Apache License 2.0
```

## Troubleshooting

See [docs/troubleshooting.md](docs/troubleshooting.md). The most common cases are a door stuck on the wrong state (fix it with the buttons), the video freezing in the browser, a camera refusing a second session, and faces not loading.

## License

Garage Heimdall is licensed under the [Apache License 2.0](LICENSE). The models and libraries it downloads keep their own licences; see the dependency table above.
