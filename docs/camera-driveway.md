# Second camera: the driveway

An optional outdoor camera outside the garage door. It runs its own, lighter pipeline next to the garage one:
- **People** inside the driveway area. A known face is announced (`face` event) **on its first match**, with no waiting for a second frame (`faces.min_matches`, default 1, applies to both cameras), and once per visit across both cameras. A generic `person` event is logged only when no face was named.
- **Vehicles** inside the driveway area, with what they are doing (`vehicle` event, field `action`):
  - `approaching`: first seen moving towards the camera;
  - `parked`: stopped for `park_seconds` (default 10) after moving;
  - `is_parked`: already standing there when first seen (not logged in the first minute after a restart);
  - `pulling_out`: a parked vehicle starts moving, or one is first seen moving away;
  - `left`: a moving vehicle drove out of view;
  - `identified`: the plate was read after the first event.
  A vehicle hidden for a moment (someone walking in front of it) keeps its identity and state.
- **Look:** whenever a plate names a vehicle, the driveway camera stores a few embeddings of it (`DATA_DIR/appearance-driveway.json`, separate from the garage camera's references: other angle, other light). A vehicle whose plate can't be read (at night under infrared, or with no front plate) is then named "by look" after three strong matches, using the same `APPEAR_MIN` / `APPEAR_MARGIN` as the garage camera, and only among vehicles not already named in view.
- **Plates:** the white plate is found by its shape and brightness in the lower part of each vehicle box, straightened to 2:1 and read (PP-OCR's text detector misses small plates seen at a slant through a wide-angle lens). The pieces either side of a state logo are joined. Registered plates name the vehicle; any other plate-like read (5 to 8 letters/digits, seen twice) is logged as text.
- It doesn't touch the door state or "who is home": those stay with the garage camera.

## Setup

1. Give the camera a local account (Tapo app → camera → ⚙ → *Advanced Settings* → *Camera Account*) and a DHCP reservation, as for the [garage camera](camera-tapo-c210.md).
2. Pass its URL as `DRIVEWAY_URL` (for example a second key `driveway_url` in the same Secret, mounted with `optional: true`). Without it, nothing changes.
3. Settings (config file or `settings.json`):

```json
"driveway": {
  "enabled": true,
  "name": "Driveway",
  "rotate": 90,
  "fps": 3,
  "park_seconds": 10,
  "area": [[0.30, 0.0], [1.0, 0.0], [1.0, 0.82], [0.42, 0.63], [0.36, 0.42], [0.24, 0.22]]
}
```

- `rotate`: 0, 90, 180 or 270 degrees clockwise, applied before anything else. Use it when the camera is mounted on its side.
- `area`: a polygon of `[x, y]` fractions of the **rotated** frame. A person or vehicle counts when the bottom-centre of its box (feet, tyres) is inside. Leave it empty for the whole frame. Draw it in **Settings → Camera areas → Driveway area** (click the corners in order), which also sets `rotate` and `park_seconds`.
- Events carry `"camera": "driveway"`, so a webhook can tell the two cameras apart. Add `vehicle` to `notifications.events` to be notified of driveway vehicles.

## Dashboard and API

- The live view shows the main camera large and the other one as a small tile in the bar under it. Click the tile to swap them; the choice is remembered in the browser. **Capture frame!** saves from the camera in the large view.
- `/frame.jpg?cam=driveway` (annotated) and `/raw.jpg?cam=driveway` (full resolution, rotated).
- `/api/stats` → `cameras[]`: per-camera `up`, `fps`, `ms`, `objects`, and for the driveway the vehicles in view.

## Pan/tilt cameras (Tapo C520WS and similar)

Tapo pan/tilt models expose ONVIF PTZ on port 2020 with the same Camera Account. `RelativeMove` in the generic translation space works; the position isn't reported, and relative moves don't retrace exactly, so aim once and save a **preset** (`SetPreset`), then return to it with `GotoPreset`. Turn off the camera's own patrol/auto-tracking in the Tapo app, or it will wander away from the area you drew.

Set `driveway.ptz_preset` to the preset's name as saved in the Tapo app (for example `"heimdall"`, case-insensitive; a token such as `"1"` also works). Heimdall looks the name up and sends the camera back to it at startup and every `ptz_return_minutes` (default 10), using the user and password from `DRIVEWAY_URL`. Looking it up by name means re-saving the preset in the app (which gives it a new token) needs no config change. `ptz_profile` is the ONVIF media profile (`profile_1` on Tapo). The garage camera has the same keys under `camera` (see [camera-tapo-c210.md](camera-tapo-c210.md)); `GET /api/stats` shows the result under `ptz`.

A Tapo C520WS gives `stream1` at 2560×1440 and `stream2` at 640×360.
