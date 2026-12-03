"""Phase 4 smoke tests. Only the four-input checkpoint fixture runs CPU fitting."""
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import keras
import numpy as np
import tensorflow as tf

import phase4_data as data
import phase4_research as research
import phase4_training as training

ROOT = Path(__file__).resolve().parents[2]


class Phase4Checks(unittest.TestCase):
    def test_grouped_rgb_deduplication_and_quick_pins(self):
        def row(path, digest, leaf=None, label="a"):
            return dict(path=path, class_id=label, sha256_rgb=digest, leaf_ids=[leaf] if leaf else [])

        raw = [
            row("a/00.png", "d1"), row("a/quick.png", "d1", "leaf:q"), row("a/angle.png", "d2", "leaf:q"),
            row("a/holdout.png", "d3", "leaf:new"), row("a/train.png", "d4"), row("a/val.png", "d5"),
            row("a/conflict.png", "d6"), row("b/conflict.png", "d6", label="b"),
        ]
        quick = [dict(raw[1], group="q", split="test"), dict(raw[4], group="t", split="train"),
                 dict(raw[5], group="v", split="validation")]
        eligible, exclusions = data.deduplicate(raw, quick)
        self.assertEqual(exclusions["exact_duplicates_removed"], 1)
        self.assertEqual(exclusions["cross_label_duplicate_hashes"], 1)
        self.assertEqual(exclusions["conflicting_group_images_removed"], 2)
        rows = data.allocate_partitions(eligible, ["a"])
        data.verify_splits(rows, quick, ["a"])
        by_name = {item["path"]: item for item in rows}
        self.assertNotIn("a/00.png", by_name)
        self.assertEqual(by_name["a/angle.png"]["split"], "test")
        self.assertTrue(by_name["a/quick.png"]["shared_test"])
        self.assertFalse(by_name["a/angle.png"]["independent_test"])
        self.assertTrue(by_name["a/holdout.png"]["independent_test"])
        with self.assertRaisesRegex(ValueError, "QUICK image changed"):
            data.deduplicate(raw, [dict(quick[0], sha256_rgb="changed")])
        with self.assertRaisesRegex(ValueError, "QUICK pins conflict"):
            data.deduplicate(raw, [quick[0], dict(raw[2], split="validation", group="elsewhere")])
        old_name = "32ea76a7-1161-4c20-b0c9-24c66f72f21e___Known leaf.JPG"
        self.assertEqual(data.source_leaf_ids(old_name, "a", {"known leaf": ["a:::10", "b:::20"]}), ["leaf:a:::10"])

    def test_resume_restores_optimizer_and_previous_commit(self):
        def tiny_graph(*args, **kwargs):
            inp = keras.Input((4,))
            return keras.Model(inp, keras.layers.Dense(2, activation="softmax", dtype="float32")(inp))

        def tiny_stream(*args, **kwargs):
            x = np.arange(32, dtype=np.float32).reshape(8, 4) / 31
            y = np.arange(8) % 2
            opts = tf.data.Options()
            opts.threading.private_threadpool_size = 1
            return tf.data.Dataset.from_tensor_slices((x, y)).batch(4).with_options(opts)

        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as temporary:
            scratch = Path(temporary)
            journal = scratch / "stage"
            settings = dict(batch_size=8, class_balance="none", fit_policy="mixed_float16")
            with patch.object(training, "model_graph", tiny_graph), patch.object(training, "make_dataset", tiny_stream):
                def run(epochs):
                    return training.fit_stage("custom_cnn", "scratch", epochs, journal, scratch, scratch,
                                              {"train": [], "validation": []}, ["a", "b"], settings)

                self.assertEqual(len(run(1)), 1)
                self.assertEqual(len(run(2)), 2)
                first, last = training.recover_checkpoint(journal)
                load = keras.models.load_model
                before = load(journal / first["checkpoint"], safe_mode=True)
                after = load(journal / last["checkpoint"], safe_mode=True)
                self.assertEqual(int(before.optimizer.iterations), 2)
                self.assertEqual(int(after.optimizer.iterations), 4)
                self.assertEqual(training.optimizer_lr(after), last["learning_rate"])
                self.assertEqual(len(last["callback_state"]), 2)
                (journal / ".epoch-003.keras.pending").write_bytes(b"interrupted")
                self.assertEqual(len(training.recover_checkpoint(journal)), 2)
                (journal / last["checkpoint"]).write_bytes(b"damaged")
                self.assertEqual(training.recover_checkpoint(journal), [first])
                rerun = run(2)[-1]
                restarted = load(journal / rerun["checkpoint"], safe_mode=True)
                self.assertEqual(int(restarted.optimizer.iterations), 4)
                for expected, restored in zip(after.get_weights(), restarted.get_weights()):
                    np.testing.assert_allclose(restored, expected, rtol=1e-6, atol=1e-7)

    def test_full_schema_exports_load_in_existing_backend(self):
        from backend.app.import_bundle import import_bundle

        audit_pointer = ROOT / ".cache" / "phase4-audited-experiment.txt"
        if not audit_pointer.is_file():
            self.skipTest("Run the full source dataset audit first.")
        audited = ROOT / audit_pointer.read_text().strip()
        dataset = audited / "bundle" / "dataset"
        metadata = data.read_json(dataset / "dataset_metadata.json")
        classes = metadata["class_names"]
        rows = data.read_json(dataset / "split_manifest.json")
        quick_dir = ROOT / "artifacts"
        quick = quick_dir / "runs" / data.read_json(quick_dir / "active.json")["directory"]
        quick_rows = data.read_json(quick / "dataset" / "split_manifest.json")
        data.verify_splits(rows, quick_rows, classes)
        self.assertEqual(data.file_sha256(dataset / "split_manifest.json"), metadata["split_sha256"])
        self.assertEqual((len(rows), len(classes)), (54284, 38))
        self.assertEqual(metadata["test_subsets"], {"shared_test": 1686, "independent_test": 1743})
        self.assertEqual(metadata["split_counts"], {"train": 37352, "validation": 8435, "test": 8497})

        source = next((ROOT / ".cache" / "agrovision-data").glob("zip-*"))
        color = data.discover_color(source, classes)
        shared_samples = {sample["source"] for sample in data.read_json(dataset / "samples.json")}
        fixture = [row for row in rows if row["path"] in shared_samples]
        fixture.extend([row for row in rows if row["independent_test"]][:3])
        self.assertEqual(len(fixture), 41)
        for row in fixture:
            self.assertEqual(data.inspect_rgb(color / row["path"]), row["sha256_rgb"])
        example = training.pixels(color / fixture[0]["path"])[None, ...].copy()
        transforms = {
            "custom_cnn": ("rgb_unit", lambda x: x / 255),
            "mobilenetv2": ("rgb_signed", keras.applications.mobilenet_v2.preprocess_input),
            "resnet50": ("bgr_centered", keras.applications.resnet50.preprocess_input),
        }
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as temporary:
            experiment = Path(temporary)
            shutil.copytree(dataset, experiment / "bundle" / "dataset")
            for name in training.MODEL_NAMES:
                state = experiment / "training" / name
                state.mkdir(parents=True)
                stage = "scratch" if name == "custom_cnn" else "fine"
                keras.mixed_precision.set_global_policy("mixed_float16")
                model = training.model_graph(name, len(classes), imagenet=False)
                if stage == "fine":
                    backbone = model.get_layer("backbone")
                    self.assertFalse(backbone.trainable)
                    training.unfreeze_upper(model, name)
                    self.assertTrue(backbone.trainable_weights)
                    self.assertTrue(all(not layer.trainable for layer in backbone.layers if
                                        isinstance(layer, keras.layers.BatchNormalization)))
                transform, reference = transforms[name]
                graph = keras.Model(model.input, model.get_layer(transform).output)
                np.testing.assert_allclose(graph(example, training=False).numpy(), reference(example.copy()), atol=2e-5)
                path = state / "fixture.keras"
                model.save(path)
                del model, graph
                data.write_json(state / "history.json", [dict(epoch=1, stage_epoch=1, stage=stage, batch_size=8, seconds=0)])
                data.write_json(state / "heldout_selection.json", {
                    "run_id": "test-fixture", "config": {"batch_size": 8, "fit_policy": "mixed_float16"},
                    "history": (state / "history.json").relative_to(experiment).as_posix(),
                    "winner": dict(stage=stage, epoch=1, checkpoint=path.relative_to(experiment).as_posix(),
                                   checkpoint_sha256=data.file_sha256(path)),
                })
                with warnings.catch_warnings(), redirect_stdout(StringIO()):
                    warnings.filterwarnings("ignore", message="The number of unique classes is greater than 50%")
                    results = research.evaluate_locked(name, experiment, experiment, color, fixture, metadata, quick,
                                                       "CPU test fixture", False)
                self.assertEqual(results["test_samples"], 41)
                self.assertEqual(results["research"]["shared_test"]["test_samples"], 38)
                self.assertEqual(results["research"]["independent_test"]["test_samples"], 3)
                self.assertEqual(sum(map(sum, results["research"]["shared_test"]["confusion_matrix"]["matrix"])), 38)
            archive = research.export_bundle(experiment)
            identifier, model_ids = import_bundle(archive, artifact_root=experiment / "isolated", verify_model=True)
            self.assertEqual(identifier, metadata["experiment_id"])
            self.assertEqual(set(model_ids), set(training.MODEL_NAMES))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    unittest.main()
