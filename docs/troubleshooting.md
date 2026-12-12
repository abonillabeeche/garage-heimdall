# Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Door shows OPEN but it's closed (or the reverse) | A wrong reference frame. Press the button for the real state. If it keeps happening, delete the newest file in `DATA_DIR/door/open/` (or `closed/`) and restart. Open references are never auto-learned. |
| Door shows OPEN for hours, closed match stays near 0.1 (`GET /api/stats` → `door.closed_score`) | The camera view changed: a pan/tilt camera came back from a reboot aimed elsewhere, or it was moved. Every real door cycle then shows up as vehicles arriving and leaving. Set `camera.ptz_preset` so Heimdall puts it back. If the new aim is wanted, redraw `areas`, move the old files out of `DATA_DIR/door/open/` and `closed/`, and press the door buttons again. |
| Door flips when the lights go off | Expected for a second or two: dark frames vote "uncertain" and need ~2.5 s of agreement. If it persists, calibrate once in infrared mode. |
| Vehicles marked "away" although they're home | The door was believed open (bad reference) while it was closed. Away decisions are skipped when the cycle mostly looked closed; fix the references and the next real cycle restores them. |
| Plate never read | Check `GET /api/plates` while the door is open: `text` shows what OCR read. Empty text means the plate is too small or blurred (move or zoom the camera, add light); vehicles without a plate read also get a per-vehicle contrast-boosted pass every `VEH_OCR_INTERVAL` s. Make sure the plate in Settings is right. |
| Vehicle with no plate in view not identified ("identifying…") | It is named by look once every vehicle that could be in view has references. Under **In view now**, press **This is …** once (ideally once in daylight and once at night). Until then it is named only by elimination: about 6 s in view, 10 OCR passes, no plate-like text, and exactly one registered vehicle not in view. |
| A vehicle facing the camera named as another one | Press **This is …** on it: that fixes the name now and teaches its look. **In view now** shows the scores (`looks like: …`); two similar body styles (two pickups) can score close, and then only a plate decides. `POST /api/appearance/clear` with `{"vehicle"}` forgets a vehicle's learned looks if a wrong label was taught. |
| A back-in vehicle not named by plate | Its plate wasn't read (too small or far, e.g. parked out on the driveway). Check `GET /api/plates`; the per-vehicle pass retries every `VEH_OCR_INTERVAL` s, and a plate read always overrides an appearance match. |
| People counted as pets | Merged boxes keep only the highest-scoring label. Raise `person_threshold` or `min_frames`. |
| An object keeps showing as a person, cat or dog (a fan, a seat headrest) | It's ignored automatically once it keeps coming back to the same place (45 s for pets, 120 s for people, then for 6 hours). Press **Not a person/pet** while it's boxed to ignore that spot for good; `POST /api/pets/clear` forgets all ignored spots. **✕** on a sighting ignores its spot on its own camera and removes it. |
| Sightings aren't checked (no ✓) | `GET /api/stats` → `verifier.state`: `loading` for about a minute after start, `no model at ...` if the image lacks it, `off` if `verifier.enabled` is false. Logs show `verify: <camera> <label> -> <verdict> {scores}`. |
| Cats reported as dogs | With only **Cats** ticked under Detection, cat/dog mix-ups are read as cats (and the reverse). |
| High CPU while the door is open | Plate OCR runs on the CPU. It's paced (`OCR_INTERVAL`, `VEH_OCR_INTERVAL`) and capped at `OCR_THREADS` (4); raise the intervals or lower the threads on small machines. |
| Live view freezes in the browser | The dashboard polls `/frame.jpg`; check that `/api/stats` shows `camera.up: true`. A pod restart takes ~20 s to reload the models. |
| `camera offline` | Wrong `CAMERA_URL`, the camera's RTSP account isn't enabled, or another client holds the single HD session. |
| `face list unavailable` | Qdrant isn't reachable from the pod, or the collection name is wrong. The error shows in the log (`faces load failed:`). |
| Pod stuck in Terminating | Older images without the SIGTERM handler. Current images exit immediately. |
| `MIOpen ... unreadable` / `xnack` warnings (ROCm) | Harmless. |
