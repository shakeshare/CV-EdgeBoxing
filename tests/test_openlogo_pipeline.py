import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "QMUL-OpenLogo" / "train_openlogo.py"
SPEC = importlib.util.spec_from_file_location("train_openlogo", MODULE_PATH)
train_openlogo = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = train_openlogo
SPEC.loader.exec_module(train_openlogo)
DOWNLOAD_SPEC = importlib.util.spec_from_file_location(
    "download_qmul_openlogo", MODULE_PATH.parent / "download_qmul_openlogo.py"
)
download_qmul_openlogo = importlib.util.module_from_spec(DOWNLOAD_SPEC)
sys.modules[DOWNLOAD_SPEC.name] = download_qmul_openlogo
DOWNLOAD_SPEC.loader.exec_module(download_qmul_openlogo)


def write_annotation(root, image_id, class_name):
    annotation_dir = root / "openlogo" / "Annotations"
    image_dir = root / "openlogo" / "JPEGImages"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    (annotation_dir / f"{image_id}.xml").write_text(
        f"""<annotation><size><width>20</width><height>10</height></size>
<object><name>{class_name}</name><bndbox><xmin>2</xmin><ymin>1</ymin>
<xmax>18</xmax><ymax>9</ymax></bndbox></object></annotation>""",
        encoding="utf-8",
    )
    Image.new("RGB", (20, 10)).save(image_dir / f"{image_id}.jpg")


def create_train_val_source(tmp_path, train_class="logo", val_class="logo"):
    split_dir = tmp_path / "supervised_imageset"
    split_dir.mkdir(parents=True)
    (split_dir / "train.txt").write_text("train-1 train-2\n", encoding="utf-8")
    (split_dir / "val.txt").write_text("val-1\n", encoding="utf-8")
    write_annotation(tmp_path, "train-1", train_class)
    write_annotation(tmp_path, "train-2", train_class)
    write_annotation(tmp_path, "val-1", val_class)


def test_prepare_uses_only_train_and_validation_and_rebuilds_stale_output(
    tmp_path, monkeypatch
):
    create_train_val_source(tmp_path)
    monkeypatch.setattr(train_openlogo, "EXPECTED_SIZES", {"train": 2, "val": 1, "test": 1})
    dataset = tmp_path / "dataset_yolo"
    dataset.mkdir()
    (dataset / "data.yaml").write_text('{"names":["stale"]}', encoding="utf-8")
    (tmp_path / "supervised_imageset" / "test.txt").write_text("test-1\n", encoding="utf-8")
    # No test XML or image is present: preparation must not try to read either.

    data_yaml = train_openlogo.prepare_dataset(tmp_path)

    config = json.loads(data_yaml.read_text(encoding="utf-8"))
    assert config["names"] == ["logo"]
    assert "test" not in config
    assert (dataset / "labels" / "train" / "train-1.txt").is_file()
    assert (dataset / "labels" / "val" / "val-1.txt").is_file()
    assert not (dataset / "images" / "test").exists()
    assert not (dataset / "labels" / "test").exists()


def test_prepare_reuses_valid_manifest_without_reparsing_or_copying(tmp_path, monkeypatch):
    create_train_val_source(tmp_path)
    monkeypatch.setattr(train_openlogo, "EXPECTED_SIZES", {"train": 2, "val": 1, "test": 1})
    data_yaml = train_openlogo.prepare_dataset(tmp_path)

    def unexpected_work(*args, **kwargs):
        pytest.fail("valid prepared data should be reused")

    monkeypatch.setattr(train_openlogo, "read_annotation", unexpected_work)
    monkeypatch.setattr(train_openlogo.shutil, "copyfile", unexpected_work)

    assert train_openlogo.prepare_dataset(tmp_path) == data_yaml


def test_prepare_rebuilds_when_manifest_file_set_is_incomplete(tmp_path, monkeypatch):
    create_train_val_source(tmp_path)
    monkeypatch.setattr(train_openlogo, "EXPECTED_SIZES", {"train": 2, "val": 1, "test": 1})
    train_openlogo.prepare_dataset(tmp_path)
    missing_label = tmp_path / "dataset_yolo" / "labels" / "val" / "val-1.txt"
    missing_label.unlink()

    train_openlogo.prepare_dataset(tmp_path)

    assert missing_label.is_file()


def test_prepare_rejects_validation_class_missing_from_train(tmp_path, monkeypatch):
    create_train_val_source(tmp_path, val_class="held-out-class")
    monkeypatch.setattr(train_openlogo, "EXPECTED_SIZES", {"train": 2, "val": 1, "test": 1})

    with pytest.raises(ValueError, match="Validation annotation val-1.*absent from training"):
        train_openlogo.prepare_dataset(tmp_path)

    assert not (tmp_path / "dataset_yolo").exists()


def test_explicit_test_evaluation_uses_source_root_and_saved_training_settings(
    tmp_path, monkeypatch
):
    create_train_val_source(tmp_path)
    split_dir = tmp_path / "supervised_imageset"
    (split_dir / "test.txt").write_text("test-1\n", encoding="utf-8")
    write_annotation(tmp_path, "test-1", "logo")
    monkeypatch.setattr(train_openlogo, "EXPECTED_SIZES", {"train": 2, "val": 1, "test": 1})
    data_yaml = train_openlogo.prepare_dataset(tmp_path)
    assert not (tmp_path / "dataset_yolo" / "labels" / "test").exists()

    captured = {}
    run_root = tmp_path / "runs" / "resume-check"
    weights = run_root / "weights"
    weights.mkdir(parents=True)
    last_checkpoint = weights / "last.pt"
    best_checkpoint = weights / "best.pt"
    last_checkpoint.write_bytes(b"synthetic last checkpoint")
    best_checkpoint.write_bytes(b"synthetic best checkpoint")
    monkeypatch.setattr(train_openlogo, "RUNS", tmp_path / "runs")
    args = SimpleNamespace(
        time=0, resume=True, name="resume-check", eval_test=True, device=None,
        data_root=tmp_path,
    )
    saved_args = SimpleNamespace(imgsz=960, batch=4, workers=2, device="cpu")

    class FakeModel:
        def __init__(self, checkpoint):
            captured["checkpoint"] = checkpoint
            self.trainer = SimpleNamespace(best=best_checkpoint, args=saved_args)

        def train(self, **kwargs):
            assert kwargs == {"resume": True, "time": 0}

        def val(self, **kwargs):
            captured.update(kwargs)
            captured["eval_config"] = json.loads(
                Path(kwargs["data"]).read_text(encoding="utf-8")
            )
            save_dir = Path(kwargs["project"]) / kwargs["name"]
            save_dir.mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(
                results_dict={"metrics/mAP50(B)": 0.75},
                save_dir=save_dir,
            )

    monkeypatch.setitem(
        sys.modules, "ultralytics",
        SimpleNamespace(
            YOLO=FakeModel,
            settings=SimpleNamespace(update=lambda _: None),
        ),
    )

    train_openlogo.train(args, data_yaml)

    assert captured["imgsz"] == 960
    assert captured["batch"] == 4
    assert captured["workers"] == 2
    assert captured["device"] == "cpu"
    assert captured["eval_config"]["test"] == "images/test"
    assert captured["eval_config"]["path"] == (tmp_path / "dataset_yolo").as_posix()
    assert Path(captured["data"]).parent.parent == tmp_path
    assert (tmp_path / "dataset_yolo" / "labels" / "test" / "test-1.txt").is_file()
    assert (run_root / "test" / "test_metrics.json").is_file()


def test_test_split_rejects_class_absent_from_training(tmp_path, monkeypatch):
    create_train_val_source(tmp_path)
    split_dir = tmp_path / "supervised_imageset"
    (split_dir / "test.txt").write_text("test-1\n", encoding="utf-8")
    write_annotation(tmp_path, "test-1", "held-out-class")
    monkeypatch.setattr(train_openlogo, "EXPECTED_SIZES", {"train": 2, "val": 1, "test": 1})
    train_openlogo.prepare_dataset(tmp_path)

    with pytest.raises(ValueError, match="Test annotation test-1.*absent from training"):
        train_openlogo.prepare_test_split(
            tmp_path, tmp_path / "dataset_yolo", ["logo"]
        )

    assert not (tmp_path / "dataset_yolo" / "images" / "test").exists()


def test_resume_does_not_evaluate_test_without_opt_in(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "resume-check" / "weights"
    run.mkdir(parents=True)
    (run / "last.pt").write_bytes(b"synthetic checkpoint")
    monkeypatch.setattr(train_openlogo, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(
        train_openlogo, "evaluate_test",
        lambda *args, **kwargs: pytest.fail("test evaluation must be opt-in"),
    )

    class FakeModel:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint
            self.trainer = SimpleNamespace(best="unused", args=SimpleNamespace())

        def train(self, **kwargs):
            assert kwargs == {"resume": True, "time": 0}

    monkeypatch.setitem(
        sys.modules, "ultralytics",
        SimpleNamespace(YOLO=FakeModel, settings=SimpleNamespace(update=lambda _: None)),
    )
    args = SimpleNamespace(
        time=0, resume=True, name="resume-check", eval_test=False, device=None
    )

    train_openlogo.train(args, tmp_path / "dataset_yolo" / "data.yaml")


def test_resume_passes_explicit_patience_and_time(tmp_path, monkeypatch):
    weights = tmp_path / "runs" / "resume-check" / "weights"
    weights.mkdir(parents=True)
    (weights / "last.pt").write_bytes(b"synthetic checkpoint")
    monkeypatch.setattr(train_openlogo, "RUNS", tmp_path / "runs")
    captured = {}

    class FakeModel:
        def __init__(self, checkpoint):
            self.trainer = SimpleNamespace(best="unused", args=SimpleNamespace())

        def train(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules, "ultralytics",
        SimpleNamespace(YOLO=FakeModel, settings=SimpleNamespace(update=lambda _: None)),
    )
    args = SimpleNamespace(
        time=47.2, patience=10, resume=True, name="resume-check", eval_test=False,
        device=None,
    )

    train_openlogo.train(args, tmp_path / "dataset_yolo" / "data.yaml")

    assert captured == {"resume": True, "patience": 10, "time": 47.2}


def test_resume_keeps_the_map50_trainer(tmp_path, monkeypatch):
    weights = tmp_path / "runs" / "resume-map50" / "weights"
    weights.mkdir(parents=True)
    (weights / "last.pt").write_bytes(b"synthetic checkpoint")
    monkeypatch.setattr(train_openlogo, "RUNS", tmp_path / "runs")
    captured = {}

    class FakeTrainer:
        def __init__(self, overrides=None, _callbacks=None):
            self.best_fitness = None

        def validate(self):
            return {'metrics/mAP50(B)': 0.47}, 0.31

    class FakeModel:
        def __init__(self, checkpoint):
            self.trainer = SimpleNamespace(best="unused", args=SimpleNamespace())

        def train(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules, "ultralytics",
        SimpleNamespace(YOLO=FakeModel, settings=SimpleNamespace(update=lambda _: None)),
    )
    monkeypatch.setattr(train_openlogo, 'map50_trainer_class', lambda: FakeTrainer)

    args = SimpleNamespace(
        resume=True, name="resume-map50", eval_test=False, device=None, best_metric='mAP50',
        time=None, patience=None,
    )

    train_openlogo.train(args, tmp_path / "dataset_yolo" / "data.yaml")

    # Without this the resumed trainer falls back to mAP50-95 while the checkpoint stored an mAP50
    # best_fitness, so `best_fitness == fitness` never matches and best.pt stops updating.
    assert captured == {"resume": True, "trainer": FakeTrainer}


def test_map50_trainer_seeds_best_fitness_from_checkpoint(monkeypatch):
    import types

    class FakeDetectionTrainer:
        def __init__(self):
            self.best_fitness = 0.45  # reloaded from the checkpoint by _load_checkpoint_state
            self.scores = [(0.40, 0.29), (0.50, 0.33)]

        def validate(self):
            map50, map5095 = self.scores.pop(0)
            return {'metrics/mAP50(B)': map50, 'metrics/mAP50-95(B)': map5095}, map5095

    detect_module = types.ModuleType('ultralytics.models.yolo.detect')
    detect_module.DetectionTrainer = FakeDetectionTrainer
    for name in ('ultralytics', 'ultralytics.models', 'ultralytics.models.yolo'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'ultralytics.models.yolo.detect', detect_module)

    trainer = train_openlogo.map50_trainer_class()()
    trainer.validate()  # a worse epoch must not lower the mark, or best.pt gets overwritten
    assert trainer.best_fitness == 0.45
    trainer.validate()
    assert trainer.best_fitness == 0.50


def test_downloader_and_trainer_defaults_share_data_root():
    assert download_qmul_openlogo.DEFAULT_OUTPUT.resolve() == train_openlogo.ROOT.resolve()
    args = train_openlogo.build_parser().parse_args([])
    assert args.data_root.resolve() == download_qmul_openlogo.DEFAULT_OUTPUT.resolve()
    assert args.val is True
    assert args.eval_test is False


def test_augmentation_presets_do_not_repeat_explicit_train_args():
    for name, preset in train_openlogo.AUG_PRESETS.items():
        assert not train_openlogo.EXPLICIT_TRAIN_ARGS & set(preset), name


def test_regularized_preset_guards_against_memorisation():
    preset = train_openlogo.AUG_PRESETS['logo_regularized']
    baseline = train_openlogo.AUG_PRESETS['logo']
    assert preset['scale'] > baseline['scale']
    assert preset['translate'] > baseline['translate']
    assert preset['mixup'] > 0
    # Ultralytics applies erasing to classification and copy-paste to polygon labels only, so both
    # must stay disabled for a box-only detection dataset.
    assert preset['erasing'] == 0.0 and preset['copy_paste'] == 0.0
    assert 'logo_regularized' in train_openlogo.build_parser().format_help()


def test_weight_decay_is_configurable():
    args = train_openlogo.build_parser().parse_args(['--weight-decay', '0.001'])
    assert args.weight_decay == 0.001
    assert train_openlogo.build_parser().parse_args([]).weight_decay == 0.0005


def test_best_metric_defaults_to_the_ultralytics_score():
    assert train_openlogo.build_parser().parse_args([]).best_metric == 'mAP50-95'
    assert train_openlogo.build_parser().parse_args(['--best-metric', 'mAP50']).best_metric == 'mAP50'


def test_map50_trainer_scores_validate_by_map50(monkeypatch):
    import types

    class FakeDetectionTrainer:
        def __init__(self):
            self.best_fitness = None
            self.scores = [(0.45, 0.30), (0.40, 0.28)]

        def validate(self):
            map50, map5095 = self.scores.pop(0)
            # Mirrors the real validate(): it advances best_fitness with the mAP50-95 score first.
            self.best_fitness = max(self.best_fitness or map5095, map5095)
            return {'metrics/mAP50(B)': map50, 'metrics/mAP50-95(B)': map5095}, map5095

    detect_module = types.ModuleType('ultralytics.models.yolo.detect')
    detect_module.DetectionTrainer = FakeDetectionTrainer
    for name in ('ultralytics', 'ultralytics.models', 'ultralytics.models.yolo'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'ultralytics.models.yolo.detect', detect_module)

    trainer = train_openlogo.map50_trainer_class()()

    _, first = trainer.validate()
    assert first == 0.45
    assert trainer.best_fitness == 0.45

    _, second = trainer.validate()
    assert second == 0.40
    # A worse epoch must not lower the mark that save_model and the stopper compare against.
    assert trainer.best_fitness == 0.45
