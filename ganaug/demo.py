"""Helpers behind the demo app (app.py). No Gradio and no MedMNIST download here, so they are easy to test.

Runtime inputs: checkpoints/<dataset>/{G_early,G_final,clf_real,clf_gan_final_100}.pt (downloaded from the GitHub
release when missing), demo_assets/<dataset>.npz (made by python -m ganaug.demo_build) and the committed results/.
"""
import io
import json
import urllib.request
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .cnn import CNNClassifier
from .config import CKPT_DIR, DATASETS, RESULTS_DIR, ROOT, Z_DIM
from .dcgan import generate, load_generator

ASSETS = ROOT / "demo_assets"
WEIGHTS_URL = "https://github.com/arjunkadampatil/GAN-medicalAugmentation/releases/download/demo-weights-v1/checkpoints.zip"
WEIGHTS = ("G_early.pt", "G_final.pt", "clf_real.pt", "clf_gan_final_100.pt")
MODELS = {"real": "Model A · real images only", "gan_final_100": "Model B · real + 100% GAN images"}
PRETTY = {"breastmnist": "BreastMNIST · breast ultrasound", "pneumoniamnist": "PneumoniaMNIST · chest X-ray"}
FIGURES = {
    "fig_metrics_vs_ratio.png": "Macro F1 and AUC vs amount of synthetic data (mean ± std over seeds)",
    "fig_real_vs_synthetic.png": "Real training images vs GAN images, per class",
    "fig_confusion.png": "Confusion matrices on the real test set",
    "fig_nearest_neighbours.png": "Memorisation check: each GAN image next to its closest real training image",
    "fig_interpolation.png": "Latent interpolation: smooth changes, no copying",
    "fig_gan_losses.png": "Generator and discriminator losses during training",
}


def missing_weights():
    return [CKPT_DIR / d / f for d in DATASETS for f in WEIGHTS if not (CKPT_DIR / d / f).exists()]


def ensure_weights(url=WEIGHTS_URL):  # zip holds checkpoints/<dataset>/*.pt
    if not missing_weights():
        return
    with urllib.request.urlopen(url, timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(ROOT)


@lru_cache
def assets(dataset):
    a = np.load(ASSETS / f"{dataset}.npz")
    as_tensor = lambda x: torch.from_numpy(x).float().div(127.5).sub(1)[:, None]  # uint8 (N,28,28) -> [-1,1] (N,1,28,28)
    return {"test": (as_tensor(a["test_x"]), torch.from_numpy(a["test_y"]).long()),
            "train": (as_tensor(a["train_x"]), torch.from_numpy(a["train_y"]).long()),
            "names": [str(n) for n in a["class_names"]]}


def class_names(dataset):
    return assets(dataset)["names"]


@lru_cache
def generator(dataset, quality):  # early = 10% of training (worse), final = end of training (better)
    return load_generator(CKPT_DIR / dataset / f"G_{quality}.pt")


@lru_cache
def classifier(dataset, setting):
    model = CNNClassifier(len(class_names(dataset)))
    model.load_state_dict(torch.load(CKPT_DIR / dataset / f"clf_{setting}.pt", map_location="cpu"))
    return model.eval()


def to_image(t, scale=4):  # (1,28,28) or (1,1,28,28) in [-1,1] -> upscaled (H,W) uint8 (nearest = crisp pixels)
    if t.dim() == 3:
        t = t[None]
    t = F.interpolate(t, scale_factor=scale, mode="nearest")[0]
    return t.add(1).mul(127.5).round().clamp(0, 255).byte()[0].numpy()


def preprocess(image):  # any uploaded image (H,W) or (H,W,C), 0..255 -> (1,1,28,28) in [-1,1]
    img = torch.from_numpy(np.asarray(image, dtype=np.float32))
    if img.ndim == 3:
        img = img[..., :3].mean(-1)  # colour (or RGBA) -> grayscale
    return F.interpolate(img[None, None], size=(28, 28), mode="area") / 127.5 - 1


def generate_images(dataset, class_name, quality, n, seed):
    labels = torch.full((int(n),), class_names(dataset).index(class_name), dtype=torch.long)
    imgs = generate(generator(dataset, quality), labels, seed=int(seed))
    return [(to_image(img), f"{class_name} #{i + 1}") for i, img in enumerate(imgs)]


@torch.no_grad()
def latent_walk(dataset, class_name, seed, steps=8):  # straight line z0 -> z1 in latent space, as one strip
    G = generator(dataset, "final")
    z0, z1 = torch.randn(2, Z_DIM, generator=torch.Generator().manual_seed(int(seed)))
    t = torch.linspace(0, 1, steps)[:, None]
    imgs = G((1 - t) * z0 + t * z1, torch.full((steps,), class_names(dataset).index(class_name)))
    return np.concatenate([to_image(img, 3) for img in imgs], axis=1)


def new_game():
    return {"score": 0, "rounds": 0, "real_left": None, "answered": True}


def new_round(dataset, state, rng=None):  # one real training image vs one GAN image of the same class, random sides
    rng = rng or np.random.default_rng()
    x, y = assets(dataset)["train"]
    i = int(rng.integers(len(y)))
    fake = generate(generator(dataset, "final"), y[i:i + 1], seed=int(rng.integers(1_000_000)))[0]
    real_left = bool(rng.integers(2))
    left, right = (x[i], fake) if real_left else (fake, x[i])
    prompt = f"Both images are labelled **{class_names(dataset)[y[i]]}**. Which one is the real scan?"
    return to_image(left, 6), to_image(right, 6), prompt, {**state, "real_left": real_left, "answered": False}


def answer(choice_left, state):
    if state.get("answered", True):
        return "Press **New round** first.", state
    correct = choice_left == state["real_left"]
    state = {**state, "answered": True, "rounds": state["rounds"] + 1, "score": state["score"] + int(correct)}
    verdict = "Correct, you spotted the real scan." if correct else "Fooled! That one was drawn by the GAN."
    return f"{verdict} {score_text(state)}", state


def score_text(state):
    if not state["rounds"]:
        return "**Score: 0 / 0**"
    return f"**Score: {state['score']} / {state['rounds']}** ({100 * state['score'] / state['rounds']:.0f}%). " \
           "Around 50% means the GAN fools you as often as a coin flip."


def random_test_image(dataset, rng=None):  # real TEST image: never used to train the GAN or the classifiers
    x, y = assets(dataset)["test"]
    i = int((rng or np.random.default_rng()).integers(len(y)))
    return to_image(x[i], 6), f"Ground truth: **{class_names(dataset)[y[i]]}** (test image #{i})"


@torch.no_grad()
def classify(dataset, image):  # same image through both CNNs -> [{class: probability}, {class: probability}]
    x = preprocess(image)
    names = class_names(dataset)
    return [dict(zip(names, torch.softmax(classifier(dataset, s)(x), 1)[0].tolist())) for s in MODELS]


def summary(dataset):
    return pd.read_csv(RESULTS_DIR / dataset / "metrics_summary.csv", index_col=0)


def fid(dataset):
    return json.loads((RESULTS_DIR / dataset / "fid.json").read_text())


def key_results():  # headline table (Markdown) for both datasets, straight from results/
    rows = ["| Dataset | Real-only F1 / AUC | Best GAN F1 | Best GAN AUC | Flip/shift F1 | FID final (floor) |",
            "|:--|:-:|:-:|:-:|:-:|:-:|"]
    for d in DATASETS:
        s, f = summary(d), fid(d)
        gan = s[s.index.str.startswith("gan_")]
        rows.append(f"| {PRETTY[d].split(' ·')[0]} | {s.loc['real', 'f1_mean']:.3f} / {s.loc['real', 'auc_mean']:.3f} "
                    f"| {gan['f1_mean'].max():.3f} | {gan['auc_mean'].max():.3f} | {s.loc['classical', 'f1_mean']:.3f} "
                    f"| {f['generator_final']['fid']:.1f} ({f['real_train_vs_real_test']['fid']:.1f}) |")
    return "\n".join(rows)


def results_view(dataset):
    d = RESULTS_DIR / dataset
    figures = [(str(d / name), caption) for name, caption in FIGURES.items() if (d / name).exists()]
    return (d / "results_table.md").read_text(encoding="utf-8"), figures
