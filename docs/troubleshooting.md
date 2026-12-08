# Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Door shows OPEN but it's closed (or the reverse) | A wrong reference frame. Press the button for the real state. If it keeps happening, delete the newest file in `DATA_DIR/door/open/` (or `closed/`) and restart. Open references are never auto-learned. |
| Door flips when the lights go off | Expected for a second or two: dark frames vote "uncertain" and need ~2.5 s of agreement. If it persists, calibrate once in infrared mode. |
| Vehicles marked "away" although they're home | The door was believed open (bad reference) while it was closed. Away decisions are skipped when the cycle mostly looked closed; fix the references and the next real cycle restores them. |
| Plate never read | Check `GET /api/plates` while the door is open: `text` shows what OCR read. Empty text means the plate is too small or blurred (move or zoom the camera, add light). Make sure the plate in Settings is right. |
| Nose-in vehicle not identified | It needs about 6 s in view, 10 OCR passes and no text at all on the vehicle. Logos or stickers read as text block it; give it a usual spot. |
| People counted as pets | Merged boxes keep only the highest-scoring label. Raise `person_threshold` or `min_frames`. |
| Live view freezes in the browser | The dashboard polls `/frame.jpg`; check that `/api/stats` shows `camera.up: true`. A pod restart takes ~20 s to reload the models. |
| `camera offline` | Wrong `CAMERA_URL`, the camera's RTSP account isn't enabled, or another client holds the single HD session. |
| `face list unavailable` | Qdrant isn't reachable from the pod, or the collection name is wrong. The error shows in the log (`faces load failed:`). |
| Pod stuck in Terminating | Older images without the SIGTERM handler. Current images exit immediately. |
| `MIOpen ... unreadable` / `xnack` warnings (ROCm) | Harmless. |
