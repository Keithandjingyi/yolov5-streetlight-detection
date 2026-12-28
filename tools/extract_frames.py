"""Extract frames from a local video into a NEW directory. Use only authorized material."""
import argparse
import re
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--every', default=90, type=int, help='save every Nth frame')
    parser.add_argument('--prefix', required=True, help='unique source-video identifier, e.g. scene01')
    args = parser.parse_args()
    if args.every <= 0:
        parser.error('--every must be greater than zero')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.prefix):
        parser.error('--prefix must use letters, digits, hyphens and underscores')
    if not args.source.is_file():
        parser.error('Source video does not exist')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output is not empty. Choose a new directory to avoid overwriting frames.')
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        parser.error('Cannot open the source video')
    args.output.mkdir(parents=True, exist_ok=True)
    frame, saved = 0, 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if frame % args.every == 0:
                ok, data = cv2.imencode('.jpg', image)
                if not ok:
                    raise RuntimeError(f'Cannot encode frame {frame}')
                with (args.output / f'{args.prefix}_{frame:06d}.jpg').open('xb') as stream:
                    stream.write(data.tobytes())
                saved += 1
            frame += 1
    finally:
        cap.release()
    if saved == 0:
        raise RuntimeError('No frames were decoded')
    print(f'Read {frame} frames. Saved {saved} images. Split source videos before labeling.')


if __name__ == '__main__':
    main()
