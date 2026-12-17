"""Demo app helpers (ganaug/demo.py): no network, no trained weights needed (tiny random models stand in)."""
import numpy as np
import pytest
import torch

from ganaug import demo as d
from ganaug.cnn import CNNClassifier
from ganaug.dcgan import Generator

NAMES = ["malignant", "normal, benign"]


@pytest.fixture
def fake_models(monkeypatch):
    torch.manual_seed(0)
    G, clf = Generator(n_classes=2).eval(), CNNClassifier(2).eval()
    x = torch.rand(10, 1, 28, 28) * 2 - 1
    y = torch.tensor([0, 1] * 5)
    monkeypatch.setattr(d, "assets", lambda dataset: {"train": (x, y), "test": (x, y), "names": NAMES})
    monkeypatch.setattr(d, "generator", lambda dataset, quality: G)
    monkeypatch.setattr(d, "classifier", lambda dataset, setting: clf)


def test_to_image_upscales_to_uint8():
    img = d.to_image(torch.full((1, 28, 28), -1.0), scale=4)
    assert img.shape == (112, 112) and img.dtype == np.uint8 and img.max() == 0
    assert d.to_image(torch.ones(1, 1, 28, 28)).min() == 255


def test_preprocess_handles_any_upload():
    rgb = np.full((300, 200, 3), 255, dtype=np.uint8)
    rgba = np.zeros((56, 56, 4), dtype=np.uint8)
    for upload, value in ((rgb, 1.0), (rgba, -1.0), (np.full((28, 28), 127.5), 0.0)):
        x = d.preprocess(upload)
        assert x.shape == (1, 1, 28, 28)
        assert torch.allclose(x, torch.full_like(x, value), atol=1e-5)


def test_preprocess_inverts_to_image():  # an example PNG (nearest x6) maps back to the exact 28x28 image
    x = torch.randint(0, 256, (1, 28, 28)).float() / 127.5 - 1
    assert torch.allclose(d.preprocess(d.to_image(x, scale=6)), x[None], atol=1e-5)


def test_generate_images_returns_captioned_gallery(fake_models):
    items = d.generate_images("breastmnist", "normal, benign", "final", 8, seed=3)
    assert len(items) == 8 and items[0][0].shape == (112, 112) and items[0][1] == "normal, benign #1"
    again = d.generate_images("breastmnist", "normal, benign", "final", 8, seed=3)
    assert np.array_equal(items[5][0], again[5][0])  # same seed, same images


def test_latent_walk_is_one_strip(fake_models):
    assert d.latent_walk("breastmnist", "malignant", seed=1, steps=8).shape == (84, 84 * 8)


def test_spot_the_fake_scoring(fake_models):
    state = d.new_game()
    assert d.answer(True, state)[0] == "Press **New round** first."
    left, right, prompt, state = d.new_round("breastmnist", state, rng=np.random.default_rng(0))
    assert left.shape == right.shape == (168, 168) and "Which one is the real scan?" in prompt
    msg, state = d.answer(state["real_left"], state)
    assert msg.startswith("Correct") and (state["score"], state["rounds"]) == (1, 1)
    assert d.answer(True, state)[1] == state  # answering twice does not count
    *_, state = d.new_round("breastmnist", state)
    msg, state = d.answer(not state["real_left"], state)
    assert msg.startswith("Fooled") and "1 / 2" in msg and "(50%)" in msg


def test_classify_returns_two_probability_dicts(fake_models):
    out = d.classify("breastmnist", np.zeros((168, 168), dtype=np.uint8))
    assert len(out) == len(d.MODELS)
    for probs in out:
        assert list(probs) == NAMES and sum(probs.values()) == pytest.approx(1.0)


def test_random_test_image_reports_ground_truth(fake_models):
    img, text = d.random_test_image("breastmnist", rng=np.random.default_rng(1))
    assert img.shape == (168, 168) and text.startswith("Ground truth: **")


def test_key_results_table_matches_committed_results():
    table = d.key_results().splitlines()
    assert len(table) == 2 + len(d.DATASETS)
    assert table[2].startswith("| BreastMNIST | 0.812 / 0.911 | 0.819 | 0.922 | 0.834 | 86.4 (59.1) |")
    assert table[3].startswith("| PneumoniaMNIST | 0.861 / 0.973 |")


def test_results_view_lists_existing_figures():
    table, figures = d.results_view("breastmnist")
    assert table.startswith("| Setting")
    assert len(figures) == len(d.FIGURES) and all(caption for _, caption in figures)


def test_missing_weights_names_every_expected_file(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "CKPT_DIR", tmp_path)
    assert len(d.missing_weights()) == len(d.DATASETS) * len(d.WEIGHTS)
