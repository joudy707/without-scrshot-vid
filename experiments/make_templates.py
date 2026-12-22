"""Run ONCE, offline, to build ar_wordsearch/templates.npz (needs Pillow and TTF fonts).
The app itself only loads the .npz file (OpenCV + NumPy only)."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.reader import normalize

if os.name == "nt":
    D = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    FONTS = ["arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf",
             "times.ttf", "timesbd.ttf"]
else:
    D = "/usr/share/fonts/truetype/"
    FONTS = ["liberation/LiberationSans-Regular.ttf", "liberation/LiberationSans-Bold.ttf",
             "dejavu/DejaVuSans.ttf", "dejavu/DejaVuSans-Bold.ttf",
             "freefont/FreeSans.ttf", "crosextra/Carlito-Regular.ttf"]
FONTS = [os.path.join(D, name) for name in FONTS]
missing = [path for path in FONTS if not os.path.isfile(path)]
if missing:
    raise SystemExit("Missing template fonts: " + ", ".join(missing))

images, labels = [], []
for path in FONTS:
    font = ImageFont.truetype(path, 80)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        im = Image.new("L", (140, 140), 0)
        ImageDraw.Draw(im).text((30, 20), ch, fill=255, font=font)
        images.append(normalize((np.array(im) > 127).astype(np.uint8) * 255))
        labels.append(ch)

out = os.path.join(os.path.dirname(__file__), "..", "ar_wordsearch", "templates.npz")
np.savez_compressed(out, images=np.array(images), labels=np.array(labels))
print("saved", len(images), "templates")
