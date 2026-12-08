# Architecture

`app/heimdall.py` is a single process with four threads:

| Thread | Does |
|---|---|
| `worker` | reads the RTSP stream (OpenCV/FFmpeg), runs `step()` on every frame at `detection.fps`, renders the annotated JPEG for the UI |
| `ocr_worker` | while the door is open: text detection in the parking area → per-box zoom (96 px high) → recognition → plate matching; publishes the latest pass in `plates` |
| `faces_worker` | reloads face embeddings from Qdrant every `faces.refresh_seconds` |
| HTTP server | dashboard, settings, JSON API, snapshots (`ThreadingHTTPServer` on :8080); Prometheus on :9100 |

## Per-frame pipeline (`step`)

1. **Door** (`door_step`): crop the door area → grayscale 160×90 → histogram equalisation → vertical Sobel (horizontal panel edges) → normalise. The similarity to each reference is a normalised dot product; the best closed and best open scores give a vote of `closed` (cs ≥ 0.5 and cs > open score), `open` (cs < 0.3 and the open score ≥ 0.25, or cs < 0.15), or `none`. Dark or flat frames vote `none`. `DOOR_VOTES` identical votes in a row flip the state.
2. **Detection**: RT-DETR v2 R18 at threshold 0.25. People and pets are filtered by `person_threshold`; vehicles by `vehicle_threshold`.
3. **People and pets**: overlapping boxes are merged (one label per object). A kind must be seen for `min_frames` frames in a row; one sighting per `cooldown`. Person boxes go to face recognition when it's enabled.
4. **Vehicles** (door open only): boxes whose bottom-centre is inside the parking area, 2–40 % of the frame, with "container" boxes dropped. A simple IoU tracker keeps per-track evidence: plate votes, OCR passes, whether any text was seen, and the spot.
5. **Identify** (`identify`):
   1. plate votes ≥ 2 for one registered vehicle → *by plate*;
   2. else, after 8 frames: a vehicle already home whose spot matches → same vehicle;
   3. else the nose-in rule (≥ `NOPLATE_FRAMES` frames, ≥ `NOPLATE_OCR` OCR passes, zero text) → *by appearance*. With several nose-in vehicles, the usual spot breaks ties.
6. **Arrivals**: the first identification of a vehicle that isn't home. It reads "arrived" if the box moved more than 6 % of the frame width since the track started, otherwise "is home".
7. **Departures and absences** (`settle_cycle`): run at door close, and every minute while the door stays open more than 3 minutes. Skipped when more than 30 % of the cycle's frames still looked closed (bad calibration).

## Plate matching

Plates are reduced to letters and digits, then mapped through a confusion table (O/Q/D/U→0, I/L/J→1, B→8, S→5, Z→2, G→6):
- A *full* match allows one wrong character over the whole plate.
- A *partial* match accepts a 3-character half (`ABC` or `D12` from `ABC D12`) only when no other registered plate shares it.

## State on disk (`DATA_DIR`)

| Path | Content |
|---|---|
| `state.json` | door state, door cycles, events, sightings, vehicles (home/since/how/spot), people last seen |
| `settings.json` | settings saved from the UI (`.bak` copies on reset) |
| `door/open/*.jpg`, `door/closed/*.jpg` | labelled reference frames (full resolution) |
| `snaps/*.jpg` | event snapshots (640×360), pruned to `retention.snapshots` |
| `captures/<id>{-raw.jpg,.jpg,.json}` | frames saved with "Capture frame!" (full-res, annotated, metadata), pruned to `retention.captures` |

A SIGTERM handler saves the state and exits immediately (the process is PID 1 in the container).
