"""Generate a tiny synthetic dataset. No external images, videos or weights are used."""
import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SIZE = 256


def draw_scene(rng, n):
    sky = rng.randint(12, 55)
    image = Image.new('RGB', (SIZE, SIZE), (sky, sky + 17, sky + 34))
    draw = ImageDraw.Draw(image)
    horizon = rng.randint(167, 192)
    for x in range(0, SIZE, 24):
        top = horizon - rng.randint(12, 80)
        draw.rectangle((x, top, x + 23, horizon), fill=(24, 34, 49))
        for y in range(top + 7, horizon - 5, 12):
            if rng.random() < .5:
                draw.rectangle((x + 6, y, x + 10, y + 5), fill=(129, 119, 79))
    draw.rectangle((0, horizon, SIZE, SIZE), fill=(48, 54, 61))
    draw.line((0, horizon + 9, SIZE, horizon + 9), fill=(147, 147, 135), width=2)
    for x in range(-10, SIZE, 52):
        draw.rectangle((x, 234, x + 23, 236), fill=(215, 214, 194))

    labels = []
    for j in range(2):
        cls = (n + j) % 2
        x = rng.randint(14, 57) + j * 122
        bottom = rng.randint(horizon + 5, 224)
        y = bottom - rng.randint(91, 157)
        length = rng.randint(30, 52)
        right = x + length
        draw.line([(x, bottom), (x, y + 9), (x + 8, y), (right, y)], fill=(167, 176, 186), width=4)
        draw.rectangle((right - 17, y - 3, right + 5, y + 6), fill=(82, 91, 99))
        bulb = (255, 244, 148) if cls == 0 else (42, 50, 58)
        draw.rectangle((right - 16, y + 2, right + 4, y + 6), fill=bulb)
        if cls == 0:
            for dx in (-12, -5, 2):
                draw.line((right + dx, y + 10, right + dx, y + 14), fill=bulb, width=2)
        left, top, right, bottom = x - 3, y - 4, right + 6, bottom + 1
        xywh = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
        labels.append(f'{cls} ' + ' '.join(f'{v / SIZE:.6f}' for v in xywh))
    return image, '\n'.join(labels) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'datasets/demo')
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Output is not empty. Reuse the existing demo or choose a new --out directory.')
    rng = random.Random(42)
    for split, count in [('train', 16), ('val', 4)]:
        images, labels = (args.out / kind / split for kind in ('images', 'labels'))
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            im, txt = draw_scene(rng, index)
            stem = f'{split}_{index:03d}'
            im.save(images / f'{stem}.png')
            (labels / f'{stem}.txt').write_text(txt, encoding='utf-8')
    print(f'Created 16 training images and 4 validation images in {args.out}')


if __name__ == '__main__':
    main()
