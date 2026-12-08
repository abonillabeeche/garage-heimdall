# Face recognition

Heimdall **reads** face embeddings from a Qdrant collection. It never enrols or writes anything.

## Expected collection format

- Vectors: 128-D, distance **Cosine**, produced by OpenCV's **SFace** (`face_recognition_sface_2021dec.onnx`) on YuNet-aligned faces. Embeddings from a different model won't match.
- Payload: `{"name": "<person>"}`. Other payload keys are ignored.
- Several points per person (different poses) improve matching.

This is exactly what the Reachy Mini *face-greeter* writes when enrolling people, so a household robot's enrolled faces work as-is.

## Settings

- **Threshold** (cosine): 0.40 by default, the same value the Reachy greeter uses. Matches seen in testing were 0.41–0.57, including in infrared.
- **Smallest face (px)**: faces narrower than this are skipped (default 36). Smaller faces give unreliable embeddings.
- **Name fixes**: map an enrolled name to the name to show, e.g. `Jon = John` for a misheard enrolment. Applied only in Heimdall.
- New people enrolled in Qdrant are picked up every `refresh_seconds` (120), or right away with **Refresh faces** on the dashboard.

## Diagnostics

The log prints one line per second while a face is visible:

```
face seen: match=Alex closest=Alex score=0.57 width=79px ir=True
```

`closest` and `score` show near-misses below the threshold. `ir=True` means the camera was in infrared night mode.
