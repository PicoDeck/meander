#!/usr/bin/env python3
"""The launcher icon: data/icon.png, 24x24, opaque, from one of the PixelLab flowers.

The launcher scales icon.png nearest-neighbour to 24x24 and keeps no alpha (transparent pixels come
out black), so the flower is composited onto C_ICON_BG, RGB (12, 16, 48), and saved as RGB. The crop
is a square from 2 px above the flower's top (its alpha > 32 bounding box), centred on the box, as
wide as the box or 36 px, whichever is more: the bloom and the upper stem, 24x24 by a BOX filter.
The same source gives the same pixels (made with Pillow 12.1.1)."""
import argparse
import pathlib

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BG = (12, 16, 48, 255)


def make(source, out):
    im = Image.open(source).convert("RGBA")
    x0, y0, x1, y1 = im.getchannel("A").point(lambda a: 255 if a > 32 else 0).getbbox()
    side = max(x1 - x0, 36)
    left = (x0 + x1) // 2 - side // 2
    top = y0 - 2
    sq = im.crop((left, top, left + side, top + side)).resize((24, 24), Image.BOX)
    icon = Image.new("RGBA", (24, 24), BG)
    icon.alpha_composite(sq)
    icon.convert("RGB").save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default=str(ROOT / "assets/src/pixellab/flower_pink_07.png"))
    ap.add_argument("--out", default=str(ROOT / "data/icon.png"))
    a = ap.parse_args()
    make(a.source, a.out)
