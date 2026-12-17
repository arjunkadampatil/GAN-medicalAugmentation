"""Builds everything the demo app needs, from the trained generators:

    python -m ganaug.demo_build

  checkpoints/<dataset>/clf_real.pt, clf_gan_final_100.pt   the two demo classifiers (seed 0, same recipe as ganaug.experiments)
  demo_assets/<dataset>.npz                                real test set + a sample of real training images (uint8)
  demo_assets/examples/<dataset>_*.png                     example test images for the Classify tab

Needs G_final.pt per dataset (python -m ganaug.train_gan ...). Run once; the app itself never downloads MedMNIST.
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image

from .augment import SyntheticPool, build_training_set, synthetic_counts
from .classifier import evaluate, train_classifier
from .config import CKPT_DIR, DATASETS, ROOT
from .data import class_names, load_dataset
from .dcgan import load_generator

ASSETS = ROOT / "demo_assets"
EPOCHS = {"breastmnist": 40, "pneumoniamnist": 15}
TRAIN_SAMPLE = 96  # real training images per class for the Spot-the-Fake game
EXAMPLES = 3  # example test images per class


def to_uint8(x):  # (N,1,28,28) in [-1,1] -> (N,28,28) uint8
    return x[:, 0].add(1).mul(127.5).round().clamp(0, 255).byte().numpy()


def build(dataset, skip_training=False):
    data = load_dataset(dataset)
    names = class_names(dataset)
    n_classes = len(names)
    x_train, y_train = data["train"]

    if not skip_training:
        metrics = {}
        for setting in ("real", "gan_final_100"):
            counts = synthetic_counts(y_train, n_classes, 1.0) if setting == "gan_final_100" else [0] * n_classes
            pool = SyntheticPool(load_generator(CKPT_DIR / dataset / "G_final.pt"), n_classes, counts) if any(counts) else None
            x, y, _ = build_training_set(x_train, y_train, pool, counts)
            model, _ = train_classifier((x, y), data["val"], n_classes, seed=0, epochs=EPOCHS[dataset])
            torch.save(model.state_dict(), CKPT_DIR / dataset / f"clf_{setting}.pt")
            metrics[setting], _ = evaluate(model, data["test"])
            print(f"[{dataset}] {setting}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics[setting].items()), flush=True)
        (CKPT_DIR / dataset / "clf_metrics.json").write_text(json.dumps(metrics, indent=2))

    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.choice(np.flatnonzero(y_train.numpy() == c), TRAIN_SAMPLE, replace=False) for c in range(n_classes)])
    x_test, y_test = data["test"]
    ASSETS.mkdir(exist_ok=True)
    np.savez_compressed(ASSETS / f"{dataset}.npz", test_x=to_uint8(x_test), test_y=y_test.numpy().astype(np.uint8),
                        train_x=to_uint8(x_train[sample]), train_y=y_train[sample].numpy().astype(np.uint8),
                        class_names=np.array(names))

    (ASSETS / "examples").mkdir(exist_ok=True)
    for c in range(n_classes):
        for k, i in enumerate(np.flatnonzero(y_test.numpy() == c)[:EXAMPLES]):
            img = Image.fromarray(to_uint8(x_test[i:i + 1])[0]).resize((168, 168), Image.NEAREST)
            img.save(ASSETS / "examples" / f"{dataset}_{names[c].split(',')[0].replace(' ', '-')}_{k + 1}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--skip-training", action="store_true", help="only re-export demo_assets/")
    a = p.parse_args()
    for d in a.datasets:
        build(d, a.skip_training)


if __name__ == "__main__":
    main()
