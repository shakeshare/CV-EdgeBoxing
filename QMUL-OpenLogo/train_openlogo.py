"""Prepare the official closed-set QMUL-OpenLogo splits and train a logo detector."""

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
WEIGHTS = ROOT / 'weights'
EXPECTED_SIZES = {'train': 15975, 'val': 2777, 'test': 8331}

# Logo appearance is rigid in shape, colour and lettering, so the stock Ultralytics recipe (mosaic on
# every epoch, RandAugment, erasing up to 40% of the image, strong saturation jitter) removes the very
# signal that separates these 352 fine-grained classes. The 'logo' preset keeps augmentation geometric.
AUG_PRESETS = {
    'logo': {
        'auto_augment': 'none', 'erasing': 0.0,
        'hsv_h': 0.01, 'hsv_s': 0.3, 'hsv_v': 0.3, 'scale': 0.3, 'translate': 0.05,
        'degrees': 0.0, 'shear': 0.0, 'perspective': 0.0, 'mixup': 0.0,
        'copy_paste': 0.0, 'fliplr': 0.5,
    },
    'ultralytics': {},
}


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


def resolve_weights(value):
    """Accept a local checkpoint, a file under weights/, or an official Ultralytics asset name."""
    path = Path(value)
    if path.is_file():
        return str(path)
    local = WEIGHTS / path.name
    if local.is_file():
        return str(local)
    if len(path.parts) == 1:
        return value
    raise FileNotFoundError(path)


def resolve_cache(value):
    return {'false': False, 'true': True, 'ram': 'ram', 'disk': 'disk'}[value.lower()]


def train(args):
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
    from ultralytics import YOLO, settings

    settings.update({key: False for key in (
        'sync', 'wandb', 'clearml', 'comet', 'mlflow', 'dvc', 'raytune', 'tensorboard',
    )})
    if args.time:
        print(f'Wall-clock limit active: {args.time} h (pass --time 0 for an unbounded run)', flush=True)
    if args.resume:
        last = RUNS / args.name / 'weights' / 'last.pt'
        if not last.is_file():
            raise FileNotFoundError(f'Nothing to resume at {last}')
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(resolve_weights(args.weights))
        model.train(
            data=str(DATA_YAML), device=args.device, epochs=args.epochs, batch=args.batch,
            imgsz=args.imgsz, workers=args.workers, project=str(RUNS), name=args.name,
            seed=42, amp=True, cache=resolve_cache(args.cache), patience=args.patience,
            cos_lr=args.cos_lr, cls_pw=args.cls_pw, fraction=args.fraction, plots=True,
            optimizer=args.optimizer, lr0=args.lr0, nbs=args.nbs, warmup_epochs=args.warmup,
            mosaic=args.mosaic, close_mosaic=args.close_mosaic, val=args.val, time=args.time,
            **AUG_PRESETS[args.aug],
        )
    best = model.trainer.best
    test_metrics = YOLO(best).val(
        data=str(DATA_YAML), split='test', device=args.device, imgsz=args.imgsz,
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
    parser.add_argument(
        '--weights', default='yolo11s.pt',
        help='checkpoint path, weights/<name>, or an official asset name to download',
    )
    parser.add_argument('--epochs', type=int, default=30,
                        help='starting hint only when --time is set; 150+ epochs is what full convergence needs')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='960 keeps more small logos (12%% under 32 px vs 26%% at 640) but costs ~2.2x')
    parser.add_argument('--batch', type=int, default=8, help='8 at 640 uses ~5 GB of the 8 GB card')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='0')
    parser.add_argument('--cache', default='false', help="true/ram/disk; ram needs >16 GB")
    parser.add_argument('--time', type=float, default=1.8,
                        help='hard wall-clock stop in hours for the training loop (final eval runs after)')
    parser.add_argument('--patience', type=int, default=40, help='only meaningful with --val')
    parser.add_argument('--optimizer', default='AdamW',
                        help="'auto' picks lr=0.002*5/(4+nc)=2.8e-05 at nc=352, far too slow here")
    parser.add_argument('--lr0', type=float, default=0.002, help='AdamW LR for a short schedule')
    parser.add_argument('--nbs', type=int, default=32,
                        help='nominal batch: 32 gives 2x the optimiser steps of 64 in a short run')
    parser.add_argument('--warmup', type=float, default=1.0, help='warmup epochs; 3 would eat 20%% of 14')
    parser.add_argument('--mosaic', type=float, default=0.2,
                        help='mosaic needs 4 decodes per sample; 0.2 keeps the I/O cost low')
    parser.add_argument('--close-mosaic', dest='close_mosaic', type=int, default=3)
    parser.add_argument('--val', action='store_true', default=False,
                        help='validate every epoch (costs ~90 s/epoch); off = validate only at the end')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='train on a random fraction of the split, e.g. 0.25 for a pilot run')
    parser.add_argument('--cos-lr', dest='cos_lr', action='store_true', default=True)
    parser.add_argument('--no-cos-lr', dest='cos_lr', action='store_false')
    parser.add_argument('--cls-pw', dest='cls_pw', type=float, default=0.0,
                        help='inverse-frequency class-weight power in [0, 1]; 0.3-0.5 helps the long tail')
    parser.add_argument('--aug', choices=sorted(AUG_PRESETS), default='logo')
    parser.add_argument('--resume', action='store_true',
                        help='continue runs/<name>/weights/last.pt (all other args are read from it)')
    parser.add_argument('--name', default='logo_2h')
    args = parser.parse_args()
    prepare_dataset()
    if not args.prepare_only:
        train(args)


if __name__ == '__main__':
    main()
