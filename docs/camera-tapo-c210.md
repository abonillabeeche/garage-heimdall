# Camera notes: TP-Link Tapo C210

- **Enable RTSP/ONVIF:** Tapo app → camera → ⚙ → *Advanced Settings* → *Camera Account*, then create a username and password. This is a local account, not your TP-Link cloud login. Ports 554 (RTSP) and 2020 (ONVIF) stay closed until you do.
- **Streams:**
  - `rtsp://USER:PASS@IP:554/stream1`: 2304×1296 H.264, about 15 fps, about 1.1 Mbit/s at night. Use this one: plates need the resolution.
  - `rtsp://USER:PASS@IP:554/stream2`: 1280×720, about 0.2 Mbit/s.
- **One HD session:** while Heimdall holds `stream1`, other clients get "Operation not permitted" on `stream1`. `stream2` still works for a second viewer. Heimdall serves a full-resolution frame at `/raw.jpg` for debugging.
- **Give it a fixed IP** (DHCP reservation) so `CAMERA_URL` doesn't break.
- **Night mode:** the camera switches to infrared black-and-white when the light drops. Calibrate the door once in that mode. Face recognition still works in infrared.
- **Plate size:** at about 5–8 m, a plate is about 60–80 px wide in `stream1` at night. That's enough with the zoom-in OCR plus a unique-half match, and daylight is easier.
- **microSD for the camera's own recording** (optional, Heimdall doesn't need it): continuous HD comes to about 12–22 GB a day, so 2 weeks is about 170–300 GB. Use a 256–512 GB *high-endurance* card (512 GB is the C210's maximum). Motion-only recording needs far less.
