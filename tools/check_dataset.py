"""Check a simple YOLOv5 directory dataset before training."""
import argparse
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def check(data_file, allow_background=False, check_groups=False):
    config = yaml.safe_load(Path(data_file).read_text(encoding='utf-8'))
    names = config.get('names', [])
    nc = len(names)
    errors, reports = [], []
    if not nc or config.get('nc', nc) != nc:
        return ['nc must match the non-empty names list'], reports
    if isinstance(names, dict) and set(names) != set(range(nc)):
        errors.append('names dictionary keys must be continuous integers starting at zero')
    root = Path(config.get('path') or '.')
    if not root.is_absolute():
        root = ROOT / root
    owners, fingerprints, group_owners = {}, {}, {}
    for split in ('train', 'val', 'test'):
        if split not in config:
            if split in ('train', 'val'):
                errors.append(f'Missing {split} in dataset YAML')
            continue
        value = config[split]
        if not isinstance(value, str):
            errors.append(f'{split}: this checker expects one image directory per split')
            continue
        images_dir = (root / value).resolve()
        if images_dir in owners:
            errors.append(f'{split}: same directory as {owners[images_dir]}')
        owners[images_dir] = split
        if not images_dir.is_dir():
            errors.append(f'{split}: missing image directory {images_dir}')
            continue
        if 'images' not in images_dir.parts:
            errors.append(f'{split}: expected an images/ component in the image path')
            continue
        parts = list(images_dir.parts)
        parts[max(i for i, p in enumerate(parts) if p == 'images')] = 'labels'
        labels_dir = Path(*parts)
        images = sorted(p for p in images_dir.rglob('*') if p.suffix.lower() in FORMATS)
        stems, counts, backgrounds = set(), Counter(), 0
        if not images:
            errors.append(f'{split}: no images found')
        for image in images:
            key = image.relative_to(images_dir).with_suffix('')
            if key in stems:
                errors.append(f'{split}/{key}: ambiguous duplicate image stem')
            stems.add(key)
            try:
                with Image.open(image) as im:
                    im.verify()
            except (OSError, ValueError) as exc:
                errors.append(f'{split}/{key}: unreadable image ({exc})')
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            previous = fingerprints.get(digest)
            if previous and previous != split:
                errors.append(f'{split}/{key}: identical image already present in {previous}')
            fingerprints[digest] = split
            if check_groups:
                match = re.fullmatch(r'(.+)_\d+', image.stem)
                if match:
                    group = match.group(1)
                    prev = group_owners.get(group)
                    if prev and prev != split:
                        errors.append(f'{split}/{key}: source group {group!r} also present in {prev}')
                    group_owners[group] = split
            label = labels_dir / key.with_suffix('.txt')
            lines = label.read_text(encoding='utf-8-sig').splitlines() if label.is_file() else []
            lines = [line for line in lines if line.strip()]
            if not lines:
                backgrounds += 1
                if not allow_background:
                    errors.append(f'{split}/{key}: missing or empty label; audit before --allow-background')
            for row, line in enumerate(lines, 1):
                try:
                    values = [float(v) for v in line.split()]
                    if len(values) != 5 or not all(math.isfinite(v) for v in values):
                        raise ValueError('expected five finite numeric fields')
                    cls, x, y, w, h = values
                    if not cls.is_integer() or not 0 <= cls < nc:
                        raise ValueError('class id out of range')
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        raise ValueError('coordinates must be normalized and dimensions positive')
                    if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
                        raise ValueError('box extends outside the image')
                    counts[int(cls)] += 1
                except ValueError as exc:
                    errors.append(f'{split}/{key}:{row}: {exc}')
        if labels_dir.exists():
            for label in labels_dir.rglob('*.txt'):
                if label.name != 'classes.txt' and label.relative_to(labels_dir).with_suffix('') not in stems:
                    errors.append(f'{split}: label without image: {label.name}')
        reports.append(f'{split}: {len(images)} images, {backgrounds} backgrounds, instances {dict(sorted(counts.items()))}')
    return errors, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--allow-background', action='store_true', help='only after auditing missing/empty labels')
    parser.add_argument('--check-groups', action='store_true', help='check video_<frame> name prefixes across splits')
    args = parser.parse_args()
    errors, reports = check(args.data, args.allow_background, args.check_groups)
    for report in reports:
        print(report)
    for error in errors[:40]:
        print('ERROR', error)
    print(f'{len(errors)} errors')
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
