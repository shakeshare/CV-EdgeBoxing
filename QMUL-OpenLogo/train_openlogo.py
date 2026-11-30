"""Prepare the official closed-set QMUL-OpenLogo splits and train YOLO."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'openlogo'
DATASET = ROOT / 'dataset_yolo'
DATA_YAML = DATASET / 'data.yaml'
RUNS = ROOT / 'runs'
WEIGHTS = ROOT.parent / 'fathomnet_detection' / 'weights' / 'yolo11n.pt'
EXPECTED_SIZES = {'train': 15975, 'val': 2777, 'test': 8331}


def read_annotation(path):
    annotation = ET.parse(path).getroot()
    width = int(annotation.findtext('size/width'))
    height = int(annotation.findtext('size/height'))
    if width <= 0 or height <= 0:
        raise ValueError(f'Invalid image dimensions in {path}')

    boxes = []
    original_count = 0
    clipped_count = 0
    for obj in annotation.findall('object'):
        name = obj.findtext('name', '').strip()
        if not name:
            raise ValueError(f'Missing class name in {path}')
        original_count += 1
        coords = tuple(
            float(obj.findtext(f'bndbox/{axis}'))
            for axis in ('xmin', 'ymin', 'xmax', 'ymax')
        )
        if not all(map(math.isfinite, coords)):
            continue
        x1, y1, x2, y2 = coords
        clipped = (
            max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
        )
        x1, y1, x2, y2 = clipped
        if x2 <= x1 or y2 <= y1:
            continue
        clipped_count += clipped != coords
        boxes.append((name, (
            (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        )))
    return boxes, original_count - len(boxes), clipped_count


def prepare_dataset():
    if DATA_YAML.is_file():
        print(f'Using prepared data at {DATA_YAML}', flush=True)
        return

    splits = {}
    all_ids = set()
    for split, expected in EXPECTED_SIZES.items():
        ids = (ROOT / 'supervised_imageset' / f'{split}.txt').read_text().split()
        unique = set(ids)
        if len(ids) != expected or len(unique) != expected or all_ids & unique:
            raise ValueError(f'Invalid official {split} split')
        splits[split] = ids
        all_ids.update(unique)

    annotations = {}
    class_names = set()
    split_stats = {}
    for split, ids in splits.items():
        counts = Counter()
        for image_id in ids:
            xml = ORIGINAL / 'Annotations' / f'{image_id}.xml'
            boxes, discarded, clipped = read_annotation(xml)
            annotations[image_id] = boxes
            class_names.update(name for name, _ in boxes)
            counts['boxes'] += len(boxes)
            counts['discarded_boxes'] += discarded
            counts['clipped_boxes'] += clipped
            counts['images_without_boxes'] += not boxes
        split_stats[split] = {'images': len(ids), **counts}
        print(f'{split}: {split_stats[split]}', flush=True)

    names = sorted(class_names)
    class_index = {name: i for i, name in enumerate(names)}
    train_names = {name for image_id in splits['train'] for name, _ in annotations[image_id]}
    print(f'{len(names)} classes total; {len(train_names)} present in train.', flush=True)

    for split, ids in splits.items():
        images = DATASET / 'images' / split
        labels = DATASET / 'labels' / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for image_id in ids:
            source = ORIGINAL / 'JPEGImages' / f'{image_id}.jpg'
            shutil.copyfile(source, images / source.name)
            rows = [
                f'{class_index[name]} ' + ' '.join(f'{value:.8f}' for value in box)
                for name, box in annotations[image_id]
            ]
            (labels / f'{image_id}.txt').write_text(''.join(row + '\n' for row in rows), encoding='ascii')
        print(f'Prepared {len(ids):,} image/label pairs for {split}.', flush=True)

    summary = {'classes': len(names), 'classes_present_in_train': len(train_names), 'splits': split_stats}
    (DATASET / 'preparation.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    config = {
        'path': DATASET.as_posix(),
        **{split: f'images/{split}' for split in splits},
        'names': names,
    }
    pending_yaml = DATA_YAML.with_suffix('.tmp')
    pending_yaml.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending_yaml.replace(DATA_YAML)


def train(args):
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
    from ultralytics import YOLO, settings

    settings.update({key: False for key in (
        'sync', 'wandb', 'clearml', 'comet', 'mlflow', 'dvc', 'raytune', 'tensorboard',
    )})
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    model = YOLO(args.weights)
    model.train(
        data=str(DATA_YAML), device=0, epochs=args.epochs, batch=args.batch,
        imgsz=args.imgsz, workers=args.workers, project=str(RUNS), name=args.name,
        seed=42, amp=True, cache=False, close_mosaic=min(5, args.epochs // 3),
    )
    best = model.trainer.best
    test_metrics = YOLO(best).val(
        data=str(DATA_YAML), split='test', device=0, imgsz=args.imgsz,
        batch=args.batch, workers=args.workers,
        project=str(model.trainer.save_dir), name='test', plots=True, verbose=False,
    )
    results = {key: float(value) for key, value in test_metrics.results_dict.items()}
    (test_metrics.save_dir / 'test_metrics.json').write_text(
        json.dumps(results, indent=2) + '\n', encoding='utf-8'
    )
    print(f'Test metrics: {results}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--name', default='yolo11n_openlogo_640')
    args = parser.parse_args()
    prepare_dataset()
    if not args.prepare_only:
        train(args)


if __name__ == '__main__':
    main()
