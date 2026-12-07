"""Prepare the official closed-set QMUL-OpenLogo splits and train a logo detector."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
WEIGHTS = ROOT / 'weights'
EXPECTED_SIZES = {'train': 15975, 'val': 2777, 'test': 8331}
PREPARATION_VERSION = 1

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
    # For fine-tuning a checkpoint that already memorises its training split (train mAP far above val)
    # more epochs cannot help, so widen the scale jitter and add light mixup regularisation.
    # erasing and copy_paste stay 0: Ultralytics applies erasing only to classification and copy-paste
    # only when instances carry polygon labels, so neither fires on detection boxes.
    'logo_regularized': {
        'auto_augment': 'none', 'erasing': 0.0,
        'hsv_h': 0.015, 'hsv_s': 0.4, 'hsv_v': 0.4, 'scale': 0.5, 'translate': 0.1,
        'degrees': 0.0, 'shear': 0.0, 'perspective': 0.0, 'mixup': 0.05,
        'copy_paste': 0.0, 'fliplr': 0.5,
    },
    'ultralytics': {},
}

# train() passes these to model.train() explicitly, so the presets must not repeat them.
EXPLICIT_TRAIN_ARGS = frozenset({
    'data', 'device', 'epochs', 'batch', 'imgsz', 'workers', 'project', 'name', 'seed', 'amp',
    'cache', 'patience', 'cos_lr', 'cls_pw', 'fraction', 'plots', 'optimizer', 'lr0', 'nbs',
    'warmup_epochs', 'mosaic', 'close_mosaic', 'val', 'time', 'weight_decay', 'trainer',
})
BEST_METRICS = ('mAP50-95', 'mAP50')


def map50_trainer_class():
    """Build a DetectionTrainer that selects best.pt and stopping by mAP50 instead of mAP50-95.

    Ultralytics weights the fitness score as [0, 0, 0, 1] over [P, R, mAP50, mAP50-95], so its
    checkpoints track localisation quality. Overriding validate() replaces that score for both the
    best-checkpoint comparison and the early-stopping stopper, which keeps the two consistent.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer

    class MAP50Trainer(DetectionTrainer):
        def validate(self):
            metrics, fitness = super().validate()
            if not metrics:
                return metrics, fitness
            fitness = float(metrics.get('metrics/mAP50(B)', fitness))
            # Parent validate() already advanced best_fitness with the mAP50-95 score, so track our
            # own high-water mark and overwrite it: mixing the two scales would skip or repeat saves.
            # A resumed run reloads best_fitness from the checkpoint, so seed the mark from it instead
            # of restarting at the current epoch, which would overwrite best.pt with worse weights.
            best = getattr(self, '_map50_best', None)
            if best is None:
                best = self.best_fitness if self.best_fitness is not None else fitness
            self._map50_best = max(best, fitness)
            self.best_fitness = self._map50_best
            return metrics, fitness

    return MAP50Trainer


def trainer_kwargs(args):
    """Pass the mAP50 trainer only when requested, on both fresh runs and --resume."""
    if getattr(args, 'best_metric', 'mAP50-95') == 'mAP50':
        return {'trainer': map50_trainer_class()}
    return {}


def read_annotation(path):
    annotation = ET.parse(path).getroot()
    width = int(annotation.findtext('size/width'))
    height = int(annotation.findtext('size/height'))
    if width <= 0 or height <= 0:
        raise ValueError(f'Invalid image dimensions in {path}')

    boxes = []
    object_names = set()
    original_count = 0
    clipped_count = 0
    for obj in annotation.findall('object'):
        name = obj.findtext('name', '').strip()
        if not name:
            raise ValueError(f'Missing class name in {path}')
        object_names.add(name)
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
    return boxes, original_count - len(boxes), clipped_count, object_names


def source_manifest(data_root, splits):
    original = data_root / 'openlogo'
    manifest = {}
    for split, ids in splits.items():
        manifest[split] = {}
        for image_id in ids:
            files = {
                'image': original / 'JPEGImages' / f'{image_id}.jpg',
                'annotation': original / 'Annotations' / f'{image_id}.xml',
            }
            manifest[split][image_id] = {}
            for kind, path in files.items():
                stat = path.stat()
                manifest[split][image_id][kind] = {
                    'size': stat.st_size,
                    'mtime_ns': stat.st_mtime_ns,
                }
    return manifest


def prepared_dataset_is_valid(dataset, splits, sources):
    try:
        manifest = json.loads((dataset / 'preparation.json').read_text(encoding='utf-8'))
        config = json.loads((dataset / 'data.yaml').read_text(encoding='utf-8'))
        names = manifest['class_names']
        if (
            manifest['version'] != PREPARATION_VERSION
            or manifest['classes'] != len(names)
            or names != sorted(set(names))
            or manifest['image_ids'] != splits
            or manifest['sources'] != sources
            or config != {
                'path': dataset.as_posix(),
                'train': 'images/train',
                'val': 'images/val',
                'names': names,
            }
        ):
            return False

        for split, ids in splits.items():
            expected_images = {f'{image_id}.jpg' for image_id in ids}
            expected_labels = {f'{image_id}.txt' for image_id in ids}
            images = dataset / 'images' / split
            labels = dataset / 'labels' / split
            if (
                not images.is_dir()
                or not labels.is_dir()
                or {path.name for path in images.iterdir()} != expected_images
                or {path.name for path in labels.iterdir()} != expected_labels
            ):
                return False
            for image_id in ids:
                prepared = images / f'{image_id}.jpg'
                if (
                    not prepared.is_file()
                    or not (labels / f'{image_id}.txt').is_file()
                    or prepared.stat().st_size != sources[split][image_id]['image']['size']
                ):
                    return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def prepare_dataset(data_root=ROOT):
    data_root = Path(data_root).expanduser().resolve()
    original = data_root / 'openlogo'
    split_root = data_root / 'supervised_imageset'
    dataset = data_root / 'dataset_yolo'
    splits = {}
    all_ids = set()
    for split in ('train', 'val'):
        expected = EXPECTED_SIZES[split]
        ids = (split_root / f'{split}.txt').read_text(encoding='utf-8').split()
        unique = set(ids)
        if len(ids) != expected or len(unique) != expected or all_ids & unique:
            raise ValueError(f'Invalid official {split} split')
        splits[split] = ids
        all_ids.update(unique)

    sources = source_manifest(data_root, splits)
    if prepared_dataset_is_valid(dataset, splits, sources):
        print(f'Reusing prepared data at {dataset / "data.yaml"}', flush=True)
        return dataset / 'data.yaml'

    annotations = {}
    train_names = set()
    val_ids = set(splits['val'])
    split_stats = {}
    for split, ids in splits.items():
        counts = Counter()
        for image_id in ids:
            xml = original / 'Annotations' / f'{image_id}.xml'
            boxes, discarded, clipped, object_names = read_annotation(xml)
            annotations[image_id] = (boxes, object_names)
            if split == 'train':
                train_names.update(name for name, _ in boxes)
            counts['boxes'] += len(boxes)
            counts['discarded_boxes'] += discarded
            counts['clipped_boxes'] += clipped
            counts['images_without_boxes'] += not boxes
        split_stats[split] = {'images': len(ids), **counts}
        print(f'{split}: {split_stats[split]}', flush=True)

    if not train_names:
        raise ValueError('Training annotations contain no usable object classes.')
    names = sorted(train_names)
    class_index = {name: i for i, name in enumerate(names)}
    for image_id, (_, object_names) in annotations.items():
        if image_id in val_ids:
            unknown = sorted(object_names - train_names)
            if unknown:
                raise ValueError(
                    f'Validation annotation {image_id} contains class(es) absent from training: '
                    f'{", ".join(unknown)}'
                )

    data_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.dataset_yolo-staging-', dir=data_root))
    try:
        for split, ids in splits.items():
            images = staging / 'images' / split
            labels = staging / 'labels' / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for image_id in ids:
                source = original / 'JPEGImages' / f'{image_id}.jpg'
                shutil.copyfile(source, images / source.name)
                boxes, _ = annotations[image_id]
                rows = [
                    f'{class_index[name]} ' + ' '.join(f'{value:.8f}' for value in box)
                    for name, box in boxes
                ]
                (labels / f'{image_id}.txt').write_text(
                    ''.join(row + '\n' for row in rows), encoding='ascii'
                )
            print(f'Prepared {len(ids):,} image/label pairs for {split}.', flush=True)

        summary = {
            'version': PREPARATION_VERSION,
            'classes': len(names),
            'class_names': names,
            'image_ids': splits,
            'sources': sources,
            'splits': split_stats,
        }
        (staging / 'preparation.json').write_text(
            json.dumps(summary, indent=2) + '\n', encoding='utf-8'
        )
        config = {
            'path': dataset.as_posix(),
            **{split: f'images/{split}' for split in splits},
            'names': names,
        }
        (staging / 'data.yaml').write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
        )

        backup = None
        if dataset.exists():
            backup = Path(tempfile.mkdtemp(prefix='.dataset_yolo-backup-', dir=data_root))
            backup.rmdir()
            dataset.rename(backup)
        try:
            staging.rename(dataset)
        except OSError:
            if backup is not None:
                backup.rename(dataset)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    print(f'{len(names)} classes present in train.', flush=True)
    return dataset / 'data.yaml'


def prepare_test_split(data_root, dataset, names):
    data_root = Path(data_root).expanduser().resolve()
    dataset = Path(dataset).expanduser().resolve()
    ids = (data_root / 'supervised_imageset' / 'test.txt').read_text(
        encoding='utf-8'
    ).split()
    unique = set(ids)
    expected = EXPECTED_SIZES['test']
    if len(ids) != expected or len(unique) != expected:
        raise ValueError('Invalid official test split')
    train_val_ids = set()
    for split in ('train', 'val'):
        train_val_ids.update(
            (data_root / 'supervised_imageset' / f'{split}.txt')
            .read_text(encoding='utf-8').split()
        )
    if train_val_ids & unique:
        raise ValueError('Invalid official test split: overlaps train or validation')

    class_index = {name: index for index, name in enumerate(names)}
    annotations = {}
    for image_id in ids:
        xml = data_root / 'openlogo' / 'Annotations' / f'{image_id}.xml'
        boxes, _, _, object_names = read_annotation(xml)
        unknown = sorted(object_names - class_index.keys())
        if unknown:
            raise ValueError(
                f'Test annotation {image_id} contains class(es) absent from training: '
                f'{", ".join(unknown)}'
            )
        annotations[image_id] = boxes

    images = dataset / 'images' / 'test'
    labels = dataset / 'labels' / 'test'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for image_id in ids:
        source = data_root / 'openlogo' / 'JPEGImages' / f'{image_id}.jpg'
        shutil.copyfile(source, images / source.name)
        rows = [
            f'{class_index[name]} ' + ' '.join(f'{value:.8f}' for value in box)
            for name, box in annotations[image_id]
        ]
        (labels / f'{image_id}.txt').write_text(
            ''.join(row + '\n' for row in rows), encoding='ascii'
        )
    print(f'Prepared {len(ids):,} image/label pairs for final test evaluation.', flush=True)


def evaluate_test(data_root, data_yaml, checkpoint, train_args, device_override=None):
    dataset = Path(data_yaml).resolve().parent
    config = json.loads(Path(data_yaml).read_text(encoding='utf-8'))
    prepare_test_split(data_root, dataset, config['names'])
    test_config = dict(config)
    test_config['test'] = 'images/test'
    with tempfile.TemporaryDirectory(prefix='.openlogo-test-config-', dir=data_root) as temp:
        test_yaml = Path(temp) / 'data.yaml'
        test_yaml.write_text(json.dumps(test_config, indent=2) + '\n', encoding='utf-8')

        from ultralytics import YOLO

        test_model = YOLO(str(checkpoint))
        test_metrics = test_model.val(
            data=str(test_yaml), split='test',
            device=device_override if device_override is not None else train_args.device,
            imgsz=train_args.imgsz, batch=train_args.batch, workers=train_args.workers,
            project=str(Path(checkpoint).resolve().parent.parent), name='test',
            plots=True, verbose=False,
        )
    results = {key: float(value) for key, value in test_metrics.results_dict.items()}
    (Path(test_metrics.save_dir) / 'test_metrics.json').write_text(
        json.dumps(results, indent=2) + '\n', encoding='utf-8'
    )
    print(f'Test metrics: {results}', flush=True)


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


def resume_overrides(args):
    """Pass only explicitly supplied limits: omitted flags keep the checkpoint's values."""
    overrides = {}
    if getattr(args, 'patience', None) is not None:
        overrides['patience'] = args.patience
    if getattr(args, 'time', None) is not None:
        overrides['time'] = args.time
    return overrides


def train(args, data_yaml):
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
        model.train(resume=True, **trainer_kwargs(args), **resume_overrides(args))
    else:
        model = YOLO(resolve_weights(args.weights))
        model.train(
            data=str(data_yaml), device=args.device or '0', epochs=args.epochs, batch=args.batch,
            imgsz=args.imgsz, workers=args.workers, project=str(RUNS), name=args.name,
            seed=42, amp=True, cache=resolve_cache(args.cache),
            patience=40 if args.patience is None else args.patience,
            cos_lr=args.cos_lr, cls_pw=args.cls_pw, fraction=args.fraction, plots=True,
            optimizer=args.optimizer, lr0=args.lr0, nbs=args.nbs, warmup_epochs=args.warmup,
            weight_decay=args.weight_decay,
            mosaic=args.mosaic, close_mosaic=args.close_mosaic, val=args.val,
            time=1.8 if args.time is None else args.time,
            **trainer_kwargs(args),
            **AUG_PRESETS[args.aug],
        )
    if args.eval_test:
        best = Path(model.trainer.best)
        if not best.is_file():
            raise FileNotFoundError(f'No best checkpoint available for test evaluation: {best}')
        evaluate_test(
            args.data_root, data_yaml, best, model.trainer.args, args.device
        )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--data-root', type=Path, default=ROOT,
                        help='downloaded OpenLogo root (same default as the downloader)')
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
    parser.add_argument('--device', default=None,
                        help='training/evaluation device (defaults to 0 for new training)')
    parser.add_argument('--cache', default='false', help="true/ram/disk; ram needs >16 GB")
    parser.add_argument('--time', type=float, default=None,
                        help='training wall-clock limit in hours (default 1.8; on --resume, omitted keeps the '
                             'checkpoint value); test evaluation is opt-in with --eval-test')
    parser.add_argument('--patience', type=int, default=None,
                        help='epochs without val improvement before stopping (default 40; on --resume, omitted '
                             'keeps the checkpoint value)')
    parser.add_argument('--optimizer', default='AdamW',
                        help="'auto' picks lr=0.002*5/(4+nc)=2.8e-05 at nc=352, far too slow here")
    parser.add_argument('--lr0', type=float, default=0.002, help='AdamW LR for a short schedule')
    parser.add_argument('--nbs', type=int, default=32,
                        help='nominal batch: 32 gives 2x the optimiser steps of 64 in a short run')
    parser.add_argument('--warmup', type=float, default=1.0, help='warmup epochs; 3 would eat 20%% of 14')
    parser.add_argument('--mosaic', type=float, default=0.2,
                        help='mosaic needs 4 decodes per sample; 0.2 keeps the I/O cost low')
    parser.add_argument('--close-mosaic', dest='close_mosaic', type=int, default=3)
    parser.add_argument('--val', dest='val', action='store_true', default=True,
                        help='validate every epoch for checkpoint selection (default)')
    parser.add_argument('--no-val', dest='val', action='store_false',
                        help='disable per-epoch validation')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='train on a random fraction of the split, e.g. 0.25 for a pilot run')
    parser.add_argument('--cos-lr', dest='cos_lr', action='store_true', default=True)
    parser.add_argument('--no-cos-lr', dest='cos_lr', action='store_false')
    parser.add_argument('--cls-pw', dest='cls_pw', type=float, default=0.0,
                        help='inverse-frequency class-weight power in [0, 1]; 0.3-0.5 helps the long tail')
    parser.add_argument('--weight-decay', dest='weight_decay', type=float, default=0.0005,
                        help='L2 regularization; raise it (e.g. 0.001) when train mAP far exceeds val')
    parser.add_argument('--best-metric', dest='best_metric', choices=list(BEST_METRICS), default='mAP50-95',
                        help='validation score used for best.pt and early stopping (Ultralytics default: mAP50-95)')
    parser.add_argument('--aug', choices=sorted(AUG_PRESETS), default='logo')
    parser.add_argument('--resume', action='store_true',
                        help='continue runs/<name>/weights/last.pt (all other args are read from it)')
    parser.add_argument('--eval-test', action='store_true',
                        help='explicitly evaluate the held-out test split after training/resume')
    parser.add_argument('--name', default='logo_2h')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.prepare_only and args.eval_test:
        parser.error('--eval-test requires training or --resume; it cannot be used with --prepare-only')
    data_yaml = prepare_dataset(args.data_root)
    if not args.prepare_only:
        train(args, data_yaml)


if __name__ == '__main__':
    main()
