"""ONNX exports used by the web demo give the same outputs as PyTorch (within 1e-4)."""
import numpy as np
import onnx
import pytest
import torch

ort = pytest.importorskip("onnxruntime")

from ganaug import demo as d  # noqa: E402
from ganaug.cnn import CNNClassifier  # noqa: E402
from ganaug.dcgan import Generator  # noqa: E402
from ganaug.export_web import OPSET, WEB, Probabilities, export_classifier, export_generator  # noqa: E402

TOL = 1e-4


def assert_opset(path):
    assert [(o.domain, o.version) for o in onnx.load(path).opset_import] == [("", OPSET)]


def run(path, **inputs):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {k: v.numpy() for k, v in inputs.items()})[0]


def check_generator(G, path):
    z, y = torch.randn(7, 100, generator=torch.Generator().manual_seed(0)), torch.tensor([0, 1, 1, 0, 1, 0, 0])
    with torch.no_grad():
        expected = G.eval()(z, y).numpy()
    assert np.abs(run(path, z=z, y=y) - expected).max() < TOL


def check_classifier(model, path):
    x = torch.rand(5, 1, 28, 28, generator=torch.Generator().manual_seed(1)) * 2 - 1
    with torch.no_grad():
        expected = Probabilities(model.eval())(x).numpy()
    got = run(path, x=x)
    assert np.abs(got - expected).max() < TOL and np.allclose(got.sum(1), 1, atol=1e-5)


def test_generator_export_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    G = Generator(n_classes=2)
    export_generator(G, tmp_path / "g.onnx")
    assert_opset(tmp_path / "g.onnx")
    assert [i.name for i in onnx.load(tmp_path / "g.onnx").graph.input] == ["z", "y"]
    check_generator(G, tmp_path / "g.onnx")


def test_classifier_export_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = CNNClassifier(2)
    export_classifier(model, tmp_path / "c.onnx")
    assert_opset(tmp_path / "c.onnx")
    check_classifier(model, tmp_path / "c.onnx")


@pytest.mark.skipif(d.missing_weights(), reason="trained checkpoints not present")
@pytest.mark.parametrize("dataset", d.DATASETS)
def test_shipped_web_models_match_checkpoints(dataset):  # the .onnx files in web/ came from these exact weights
    models = WEB / "public" / "models"
    for path in models.glob(f"{dataset}_*.onnx"):
        assert_opset(path)
    for q in ("early", "final"):
        check_generator(d.generator(dataset, q), models / f"{dataset}_G_{q}.onnx")
    for s in d.MODELS:
        check_classifier(d.classifier(dataset, s), models / f"{dataset}_clf_{s}.onnx")
