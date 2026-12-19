"""Original synthetic fixtures. Run from any directory with Python."""
from pathlib import Path
from random import Random

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent


def plate(number, seed, palette):
    rng = Random(seed)
    stencil = np.zeros((480, 480), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(number, font, 7, 36)
    cv2.putText(stencil, number, ((480-w)//2, (480+h)//2), font, 7, 255, 36)
    image = Image.new("RGB", (480, 480), "white")
    draw = ImageDraw.Draw(image)
    for y in range(12, 470, 12):
        for x in range(12, 470, 12):
            u, v = x + rng.randint(-1, 1), y + rng.randint(-1, 1)
            if (u-240)**2 + (v-240)**2 > 222**2:
                continue
            r = rng.choice([4, 5])
            color = rng.choice(palette[int(stencil[v, u] > 0)])
            draw.ellipse((u-r, v-r, u+r, v+r), fill=color)
    image.save(ROOT / f"dots-{number}.png")


if __name__ == "__main__":
    plate("7", 92, [("#86ae74", "#a1bb73"), ("#d87350", "#ed9260")])
    plate("23", 18, [("#508ac1", "#639ac5"), ("#e29543", "#e8ac4c")])
    chart = Image.new("RGB", (720, 440), "#f7f5ef")
    pen = ImageDraw.Draw(chart)
    for i, color in enumerate(["#c73c59", "#eb793d", "#eabd42", "#439758", "#3279af", "#71529d"]):
        x = 32 + i * 112
        for j, alpha in enumerate([1, .7, .4]):
            rgb = bytes.fromhex(color[1:])
            fill = tuple(round(255 + alpha * (v - 255)) for v in rgb)
            y = 30 + j * 130
            pen.rounded_rectangle((x, y, x+94, y+115), 16, fill)
    chart.save(ROOT / "swatches.jpg", quality=95)
