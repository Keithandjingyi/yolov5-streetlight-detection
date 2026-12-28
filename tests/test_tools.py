"""Run with python -m unittest discover -s tests. Fixtures remain under ignored artifacts/."""
import sys
import unittest
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from check_dataset import check
from make_demo import SIZE, draw_scene
import random


class DatasetToolsTest(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / 'artifacts/tool-tests' / uuid.uuid4().hex
        self.data = self.root / 'data.yaml'
        for split in ('train', 'val'):
            (self.root / 'images' / split).mkdir(parents=True, exist_ok=True)
            labels = self.root / 'labels' / split
            labels.mkdir(parents=True, exist_ok=True)
            image, txt = draw_scene(random.Random(10 if split == 'train' else 20), 0)
            image.save(self.root / 'images' / split / f'{split}_000.png')
            (labels / f'{split}_000.txt').write_text(txt, encoding='utf-8')
        self.config = {'path': str(self.root), 'train': 'images/train', 'val': 'images/val',
                       'nc': 2, 'names': ['on', 'off']}
        self.write_config()

    def write_config(self):
        self.data.write_text(yaml.safe_dump(self.config), encoding='utf-8')

    def test_valid_synthetic_data(self):
        errors, reports = check(self.data, check_groups=True)
        self.assertEqual(errors, [])
        self.assertEqual(len(reports), 2)

    def test_same_directory_rejected(self):
        self.config['val'] = 'images/train'
        self.write_config()
        errors, _ = check(self.data)
        self.assertTrue(any('same directory' in e for e in errors))
        self.assertTrue(any('identical image' in e for e in errors))

    def test_invalid_box_rejected(self):
        (self.root / 'labels/train/train_000.txt').write_text('2 0.5 0.5 0.1 0.1\n')
        errors, _ = check(self.data)
        self.assertTrue(any('class id out of range' in e for e in errors))
        (self.root / 'labels/train/train_000.txt').write_text('0 0.9 0.5 0.5 0.1\n')
        errors, _ = check(self.data)
        self.assertTrue(any('outside the image' in e for e in errors))

    def test_background_requires_explicit_option(self):
        (self.root / 'labels/train/train_000.txt').write_text('')
        errors, _ = check(self.data)
        self.assertTrue(any('missing or empty' in e for e in errors))
        self.assertEqual(check(self.data, allow_background=True)[0], [])

    def test_video_group_overlap(self):
        for split in ('train', 'val'):
            image, txt = draw_scene(random.Random(40 if split == 'train' else 50), 0)
            index = 3 if split == 'train' else 6
            stem = f'scene01_{index:06d}'
            image.save(self.root / 'images' / split / f'{stem}.png')
            (self.root / 'labels' / split / f'{stem}.txt').write_text(txt, encoding='utf-8')
        errors, _ = check(self.data, check_groups=True)
        self.assertTrue(any('source group' in e for e in errors))

    def test_generator_is_deterministic(self):
        a, atxt = draw_scene(random.Random(42), 0)
        b, btxt = draw_scene(random.Random(42), 0)
        self.assertEqual(a.size, (SIZE, SIZE))
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(atxt, btxt)
        self.assertEqual(len(atxt.splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
