"""Build the Garage Heimdall icon: the Harvey mascot (head and helmet) as a security guard.
Helmet recoloured to the dashboard's teal/mint, headlamp turned into a camera lens with a red REC dot,
a mint shield badge, on a dark-green rounded tile. Usage: python make_icon.py <harvey-master.png> <out dir>"""
import colorsys, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 1024  # work at high resolution, downscale at the end
src = Image.open(sys.argv[1]).convert("RGBA")
out_dir = sys.argv[2]

# --- recolour the yellow/orange helmet to teal (keeps shading), only in the helmet band
a = np.asarray(src).astype(np.float32) / 255
rgb, alpha = a[..., :3], a[..., 3]
h, w = alpha.shape
hsv = np.zeros_like(rgb)
flat = rgb.reshape(-1, 3)
hsv = np.array([colorsys.rgb_to_hsv(*p) for p in flat]).reshape(h, w, 3)
# helmet outline (in 600 px master coordinates), traced so the fur and ears are left alone
poly = [(18, 245), (60, 185), (150, 85), (260, 8), (385, 8), (485, 58), (548, 150), (558, 250), (588, 352), (568, 368),
        (538, 292), (470, 280), (400, 272), (250, 246), (100, 262), (18, 275)]
from PIL import ImageDraw as _D
mimg = Image.new("L", (w, h), 0)
_D.Draw(mimg).polygon([(x * w / 600, y * h / 600) for x, y in poly], fill=255)
inside = np.asarray(mimg) > 0
helmet = inside & (hsv[..., 0] > 0.02) & (hsv[..., 0] < 0.17) & (hsv[..., 1] > 0.38) & (hsv[..., 2] > 0.14)
new = hsv.copy()
new[..., 0][helmet] = 0.44          # teal-green
new[..., 1][helmet] = np.clip(hsv[..., 1][helmet] * 0.85, 0, 1)
new[..., 2][helmet] = np.clip(hsv[..., 2][helmet] * 0.70, 0, 1)
rgb2 = np.array([colorsys.hsv_to_rgb(*p) for p in new.reshape(-1, 3)]).reshape(h, w, 3)
mascot = Image.fromarray((np.dstack([rgb2, alpha]) * 255).astype(np.uint8), "RGBA")

# --- tile
tile = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(tile)
d.rounded_rectangle((0, 0, S - 1, S - 1), radius=210, fill=(9, 40, 34, 255))
d.rounded_rectangle((18, 18, S - 19, S - 19), radius=195, outline=(48, 186, 120, 255), width=22)

m = mascot.resize((880, 880), Image.LANCZOS)
ox, oy = (S - 880) // 2 - 10, 92
tile.alpha_composite(m, (ox, oy))

# --- camera lens over the headlamp (lamp centre is ~(108, 55), housing radius ~31 in the 300 px master)
k = 880 / src.width
cx, cy, r = ox + 108 * k, oy + 55 * k, 28 * k
d = ImageDraw.Draw(tile)
d.ellipse((cx - r * 1.12, cy - r * 1.12, cx + r * 1.12, cy + r * 1.12), fill=(20, 24, 28, 255))
d.ellipse((cx - r * 0.95, cy - r * 0.95, cx + r * 0.95, cy + r * 0.95), fill=(34, 48, 62, 255), outline=(150, 170, 185, 255), width=6)
d.ellipse((cx - r * 0.62, cy - r * 0.62, cx + r * 0.62, cy + r * 0.62), fill=(12, 22, 40, 255), outline=(70, 110, 160, 255), width=6)
d.ellipse((cx - r * 0.30, cy - r * 0.30, cx + r * 0.30, cy + r * 0.30), fill=(40, 90, 170, 255))
d.ellipse((cx - r * 0.55, cy - r * 0.55, cx - r * 0.25, cy - r * 0.25), fill=(220, 235, 255, 230))   # glint
d.ellipse((cx + r * 0.95, cy - r * 1.35, cx + r * 1.55, cy - r * 0.75), fill=(240, 45, 45, 255), outline=(255, 255, 255, 255), width=8)  # REC

# --- shield badge, bottom right
bx, by, bw = 690, 640, 270
sh = [(bx, by), (bx + bw, by), (bx + bw, by + bw * 0.55), (bx + bw / 2, by + bw * 1.12), (bx, by + bw * 0.55)]
shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(shadow).polygon([(x + 10, y + 14) for x, y in sh], fill=(0, 0, 0, 140))
tile.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(10)))
d = ImageDraw.Draw(tile)
d.polygon(sh, fill=(48, 186, 120, 255), outline=(230, 255, 240, 255), width=14)
inner = [(bx + 34, by + 32), (bx + bw - 34, by + 32), (bx + bw - 34, by + bw * 0.53), (bx + bw / 2, by + bw * 0.98), (bx + 34, by + bw * 0.53)]
d.polygon(inner, fill=(30, 140, 92, 255))
d.line([(bx + 72, by + 150), (bx + 120, by + 205), (bx + 205, by + 92)], fill=(255, 255, 255, 255), width=34, joint="curve")

os.makedirs(out_dir, exist_ok=True)
tile.resize((512, 512), Image.LANCZOS).save(f"{out_dir}/icon-512.png")
tile.resize((180, 180), Image.LANCZOS).save(f"{out_dir}/apple-touch-icon.png")
tile.resize((96, 96), Image.LANCZOS).save(f"{out_dir}/icon-96.png")
tile.resize((64, 64), Image.LANCZOS).save(f"{out_dir}/favicon.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
tile.resize((32, 32), Image.LANCZOS).save(f"{out_dir}/favicon-32.png")
print("ok")
