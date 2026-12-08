# Calibrating the door

Heimdall decides open or closed by comparing the **door area** with reference frames you label. Until there's at least one *closed* reference, the dashboard shows **CALIBRATING**.

## Steps

1. **Settings → Camera areas:** draw the door rectangle tightly around the door opening. Include the panels, not the walls or the opener.
2. Main page, door **closed**, lights in their usual state: press **This frame is CLOSED**.
3. Door **open** with nothing unusual in front of it: press **This frame is OPEN**.
4. Repeat steps 2–3 once **at night / lights off**. Most cameras switch to black-and-white infrared then, which looks different.
5. *(Optional)* Repeat in daylight.

The buttons ask for confirmation. They also refuse to save "open" when the frame clearly matches the closed references, and the other way round. That protects against a wrong click.

## What's learned automatically

- **Closed** frames are added on their own, at most once every 30 minutes. That only happens when the door has been closed for over a minute, the match is good but not perfect (0.5–0.8), and nobody is in view. This covers day, night and infrared over time.
- **Open** frames are **never** learned automatically: an open door can look like anything.

## Fixing a wrong state

If the dashboard shows the wrong state, press the button for the state you actually see. A wrong reference can be removed by deleting its file under `DATA_DIR/door/open|closed/` (the file name is the Unix time it was taken) and restarting.

If you **change the door rectangle**, the references are re-scored against the new area. Calibrate again if the scores (shown as `closed-match` on the door card) look off.
