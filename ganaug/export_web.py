"""Exports everything the static web demo (web/) needs:

    python -m ganaug.export_web

  web/public/models/<dataset>_G_{early,final}.onnx     generators: z (N,100) float32, y (N,) int64 -> image (N,1,28,28) in [-1,1]
  web/public/models/<dataset>_clf_{real,gan_final_100}.onnx   classifiers: x (N,1,28,28) in [-1,1] -> class probabilities
  web/public/samples/<dataset>_{train,test}.png         real images as one sprite sheet (28x28 tiles, row-major)
  web/public/figures/<dataset>/*.webp                  result figures
  web/src/data/demo.json                               class names, sprite labels, results tables, FID

Needs the checkpoints (python -m ganaug.demo_build, or the demo-weights release) and demo_assets/.
"""
import json
import math

import numpy as np
import torch
from PIL import Image

from . import demo as d
from .config import DATASETS, RESULTS_DIR, ROOT, Z_DIM

WEB = ROOT / "web"
OPSET = 17
TEST_PER_CLASS = 12  # Classify tab examples per class


class Probabilities(torch.nn.Module):  # classifier + softmax, so the browser gets probabilities directly
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)


# TorchScript exporter (dynamo=False): the torch.export-based one cannot write the classifier's global average pool at
# opset 17 and silently keeps opset 18.
def export_generator(G, path):
    torch.onnx.export(G.eval(), (torch.randn(2, Z_DIM), torch.tensor([0, 1])), path, input_names=["z", "y"],
                      output_names=["image"], opset_version=OPSET, dynamo=False,
                      dynamic_axes={"z": {0: "n"}, "y": {0: "n"}, "image": {0: "n"}})


def export_classifier(model, path):
    torch.onnx.export(Probabilities(model.eval()).eval(), (torch.zeros(2, 1, 28, 28),), path, input_names=["x"],
                      output_names=["probs"], opset_version=OPSET, dynamo=False,
                      dynamic_axes={"x": {0: "n"}, "probs": {0: "n"}})


def sprite(images):  # (N,28,28) uint8 -> one grayscale PNG, 16 tiles per row
    cols = 16
    rows = math.ceil(len(images) / cols)
    sheet = np.zeros((rows * 28, cols * 28), dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        sheet[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = img
    return Image.fromarray(sheet, mode="L")


def results(dataset):
    s, f = d.summary(dataset), d.fid(dataset)
    rows = [{"setting": k, **{m: round(float(s.loc[k, m]), 6) for m in s.columns}} for k in s.index]
    return {"rows": rows, "fid": {k: round(v["fid"], 1) for k, v in f.items() if isinstance(v, dict)}}


def main():
    for sub in ("models", "samples"):
        (WEB / "public" / sub).mkdir(parents=True, exist_ok=True)
    manifest = {"datasets": {}}
    for ds in DATASETS:
        for q in ("early", "final"):
            export_generator(d.generator(ds, q), WEB / "public" / "models" / f"{ds}_G_{q}.onnx")
        for s in d.MODELS:
            export_classifier(d.classifier(ds, s), WEB / "public" / "models" / f"{ds}_clf_{s}.onnx")

        a = np.load(d.ASSETS / f"{ds}.npz")
        test_idx = np.concatenate([np.flatnonzero(a["test_y"] == c)[:TEST_PER_CLASS] for c in range(len(a["class_names"]))])
        sprite(a["train_x"]).save(WEB / "public" / "samples" / f"{ds}_train.png", optimize=True)
        sprite(a["test_x"][test_idx]).save(WEB / "public" / "samples" / f"{ds}_test.png", optimize=True)

        fig_dir = WEB / "public" / "figures" / ds
        fig_dir.mkdir(parents=True, exist_ok=True)
        figures = []
        for name, caption in d.FIGURES.items():
            img = Image.open(RESULTS_DIR / ds / name).convert("RGB")
            img.thumbnail((1200, 1200))
            img.save(fig_dir / name.replace(".png", ".webp"), quality=80, method=6)
            figures.append({"src": f"figures/{ds}/{name.replace('.png', '.webp')}", "caption": caption,
                            "width": img.width, "height": img.height})

        manifest["datasets"][ds] = {
            "title": d.PRETTY[ds], "classes": [str(n) for n in a["class_names"]],
            "train_labels": a["train_y"].tolist(), "test_labels": a["test_y"][test_idx].tolist(),
            "figures": figures, **results(ds),
        }
    (WEB / "src" / "data").mkdir(parents=True, exist_ok=True)
    (WEB / "src" / "data" / "demo.json").write_text(json.dumps(manifest, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main()
