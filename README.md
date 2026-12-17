# Does Synthetic Data Help? GAN Augmentation for Small Medical Datasets

[![Live demo](https://img.shields.io/badge/demo-live%20on%20Vercel-4F46E5?logo=vercel&logoColor=white)](https://gan-medical-augmentation.vercel.app)
[![CI](https://github.com/arjunkadampatil/GAN-medicalAugmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/arjunkadampatil/GAN-medicalAugmentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-06B6D4?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web%20(WASM)-06B6D4)
![React](https://img.shields.io/badge/React-19-4F46E5?logo=react&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-334155)](LICENSE)

> A class-conditional DCGAN makes extra training images for two small medical datasets; an honest, multi-seed
> study shows **GAN images did not raise macro F1, while +200% GAN data gave the best AUC**.

**Team 33 · Project P33 · Deep Learning, Sitare University** ·
**[Try the live demo](https://gan-medical-augmentation.vercel.app)**: the GAN and both classifiers run in your browser

Medical imaging datasets are small and imbalanced. We train a **class-conditional DCGAN** on the real
training images of [MedMNIST v2](https://medmnist.com/), add 0 / 50 / 100 / 200 % synthetic images to the
training set, and measure whether a CNN classifier gets better on a **held-out, purely real test set**.
We also vary the *quality* of the synthetic data (an early vs. a fully trained generator, scored with FID/KID)
to separate the effect of **how much** synthetic data is added from **how good** it is.

## Key results

| | BreastMNIST (546 train images) | PneumoniaMNIST (4,708 train images) |
|---|---|---|
| Real-only macro F1 / AUC | **0.812** / 0.911 | **0.861** / 0.973 |
| Best GAN setting, macro F1 | 0.819 (class balancing, p = 0.74) | 0.855 (+200 %, p = 0.65) |
| Best AUC | **0.922** (+200 % GAN) | **0.976** (+200 % GAN) |
| Flip/shift augmentation, F1 | **0.834** (best) | 0.755 (worst — mirrored chests are anatomically wrong) |
| FID final / early generator (real-vs-real floor) | 86.4 / 134.9 (59.1) | 108.1 / 193.3 (25.3) |
| Generated images closer to a training image than 95 % of unseen real images (≈5 % expected) | 0 % | 1.9 % |

- **GAN images did not raise macro F1** on either dataset at any amount (50–200 %); no difference is significant over 5 (3) seeds.
- **Quality matters**: the final generator beats the early one in AUC at every ratio.
- **+200 % synthetic gives the best AUC** on both datasets, and on PneumoniaMNIST cuts seed-to-seed F1 variance from 0.021 to 0.004.
- **No memorisation**: the generator does not copy training images (nearest-neighbour check), though sample diversity is limited.

Full tables: [`results/breastmnist/results_table.md`](results/breastmnist/results_table.md),
[`results/pneumoniamnist/results_table.md`](results/pneumoniamnist/results_table.md) · report source: [`report/`](report/).

<p align="center">
  <img src="results/breastmnist/fig_metrics_vs_ratio.png" width="95%"><br>
  <em>BreastMNIST: metrics vs amount of synthetic data — final (blue) vs early (red) generator, grey band = flip/shift.</em>
</p>
<p align="center">
  <img src="results/breastmnist/fig_real_vs_synthetic.png" width="49%">
  <img src="results/pneumoniamnist/fig_real_vs_synthetic.png" width="49%"><br>
  <em>Real images vs early and final DCGAN samples (left: breast ultrasound, right: chest X-ray).</em>
</p>

## Dataset choice

The Issue #1 exploration (`notebooks/01_dataset_exploration.ipynb`) compared both MedMNIST candidates and picked
**PneumoniaMNIST** for GAN training because it has 4,708 training images (BreastMNIST: 546). We kept it, and also ran
the full study on **BreastMNIST**, because a tiny, imbalanced dataset (27 % malignant) is exactly where synthetic data is
supposed to help most. The report treats BreastMNIST as the main stress test and PneumoniaMNIST as the larger-data check.
Both use the official MedMNIST train / val / test splits at 28×28.
Detailed dataset notes (statistics, leakage safeguards, loader usage) from Issue #1: [`docs/DATASET.md`](docs/DATASET.md).

## Interactive demo

**[Open the live demo](https://gan-medical-augmentation.vercel.app)** — a static site: the trained models run in your
browser with ONNX Runtime Web (WebAssembly), so there is no server and no cold start, and no image leaves your device.

<p align="center"><img src="docs/screenshots/web-generate.png" width="95%" alt="Web demo: header with key results and the Generate tab showing 16 synthetic breast ultrasound images"></p>

| Tab | What you can do |
|---|---|
| Generate | Pick dataset, class, generator checkpoint (early or final) and seed; the generator draws a grid of new scans |
| Spot the Fake | A real training scan vs a GAN scan of the same class: guess which is real, with a running score |
| Classify | A real test image (or your upload) through Model A (real only) and Model B (real + 100 % GAN), side by side, with probabilities |
| Results | Every setting's accuracy / macro F1 / AUC (mean ± std over seeds), FID, and all figures |
| How it works | The pipeline as a diagram, plus the model sizes |

<p align="center">
  <img src="docs/screenshots/web-spot-the-fake.png" width="49%" alt="Spot the Fake tab: a real and a GAN image side by side with a score">
  <img src="docs/screenshots/web-classify.png" width="49%" alt="Classify tab: two models' class probabilities for the same test image">
</p>
<p align="center">
  <img src="docs/screenshots/web-dark-results.png" width="62%" alt="Dark mode with the key results table">
  <img src="docs/screenshots/web-mobile.png" width="22%" alt="The Generate tab on a 360 px wide phone screen">
</p>

### How the web demo works

| | |
|---|---|
| Models | 4 generators (early + final, both datasets) and 4 classifiers exported to ONNX (opset 17, float32) by [`ganaug/export_web.py`](ganaug/export_web.py); [`tests/test_onnx.py`](tests/test_onnx.py) checks every output against PyTorch within 1e-4 |
| Loading | Initial page: about 80 KB of JavaScript (gzip) plus fonts. The WebAssembly runtime (about 3.9 MB gzip) and each model (generator 10.4 MB, classifier 1.2 MB) load only when a tab first needs them, then stay cached |
| Data | Real images ship as two small sprite sheets per dataset (`web/public/samples/`, 240 KB in total); figures as WebP |
| Noise | A seeded PRNG + Box–Muller in the browser, so the same seed gives the same images (they differ from the PyTorch app's images, which use torch's RNG) |
| Lighthouse | Production build: mobile 98 / 100 / 100 / 100, desktop 100 / 100 / 100 / 100 (performance / accessibility / best practices / SEO) |

```bash
cd web
npm ci
npm run dev                        # http://localhost:5173
npm run build && npm run preview   # production build on http://localhost:4174
```

To refresh the exported models, sprites, figures and `web/src/data/demo.json` after retraining:
`python -m ganaug.export_web`.

### Local Gradio app

[`app.py`](app.py) is the same demo in Python (Gradio), for local use. It runs the PyTorch checkpoints directly and
adds a latent-space walk.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python app.py                      # http://127.0.0.1:7860; downloads the demo weights (about 43 MB) on first start
```

The weights come from the [`demo-weights-v1` release](https://github.com/arjunkadampatil/GAN-medicalAugmentation/releases/tag/demo-weights-v1)
(`checkpoints.zip`: both generators per dataset plus the two demo classifiers). To rebuild them yourself, train the
generators (see [Reproduce](#reproduce)) and run `python -m ganaug.demo_build`, or run
[`notebooks/train_for_demo.ipynb`](notebooks/train_for_demo.ipynb) in Colab and unzip the downloaded `checkpoints.zip`
in the repository root. `demo_assets/` holds the real MedMNIST test images and a small training sample, so neither demo
downloads the dataset.

| Demo classifier (seed 0, real test set) | BreastMNIST F1 / AUC | PneumoniaMNIST F1 / AUC |
|---|---|---|
| Model A · real only | 0.809 / 0.923 | 0.886 / 0.975 |
| Model B · real + 100 % GAN | 0.595 / 0.910 | 0.853 / 0.978 |

These are single runs. Model B on BreastMNIST happens to be a weak seed; over 5 seeds the +100 % setting averages
F1 0.758 ± 0.080 (see Key results), the largest seed-to-seed spread of any setting.

### Architecture

```mermaid
flowchart LR
  subgraph Study["Offline study (ganaug/, PyTorch, CPU)"]
    D[(MedMNIST v2<br/>train / val / test)] -->|train split| G[Conditional DCGAN<br/>train_gan.py]
    G --> GE[G_early] & GF[G_final]
    GE & GF --> FID[FID / KID +<br/>memorisation check]
    GE & GF --> AUG[augment.py<br/>+50/100/200% or balance]
    D -->|train split| AUG
    AUG --> CLF[CNN × seeds<br/>classifier.py]
    D -->|val: model selection| CLF
    CLF -->|real test split only| RES[results/<br/>tables + figures]
  end
  GE & GF --> DB[demo_build.py<br/>demo classifiers]
  DB --> EX[export_web.py<br/>ONNX opset 17]
  RES --> EX
  subgraph Web["Web demo (web/, static on Vercel)"]
    UI[React + Tailwind] --> ORT[ONNX Runtime Web<br/>WebAssembly]
    ORT --> M[(models/*.onnx<br/>lazy-loaded)]
    UI --> S[(sample sprites,<br/>figures, demo.json)]
  end
  EX --> M & S
  DB --> GR[app.py · Gradio<br/>local only]
```

## Pipeline

```
MedMNIST v2 (official train / val / test splits)
      │
      ├── train ──► conditional DCGAN ──► G_early (≈10% of training) , G_final
      │                                        │
      │                                        ├──► FID / KID vs. real train images
      │                                        ▼
      ├── train ──► + synthetic images (0/50/100/200 %, same class ratio, nested subsets)
      │                │                        + GAN class balancing, + flip/shift baseline
      │                ▼
      │           CNN classifier × 5 seeds (best checkpoint by validation AUC)
      │
      └── test (real only, never seen by the GAN) ──► accuracy, precision, recall, F1, AUC, confusion matrix
```

**No leakage:** the GAN is trained on the training split only; validation and test sets contain only real
images and are identical in every experiment (enforced in `ganaug/augment.py`, checked in `tests/`).

## Repository layout

| Path | What it does | Issue |
|---|---|---|
| `src/data/dataset.py`, `notebooks/01_dataset_exploration.ipynb`, `tests/test_dataset.py`, `docs/DATASET.md` | MedMNIST loaders, split-overlap (leakage) checks, dataset exploration | #1 |
| `ganaug/config.py`, `ganaug/data.py` | Shared paths/seeds; tensors in [-1, 1] built on the #1 loaders, random-shift helper | #2 |
| `ganaug/cnn.py`, `ganaug/classifier.py` | CNN classifier, training with best-val-AUC selection, metrics | #2 |
| `ganaug/dcgan.py` | Conditional DCGAN generator and discriminator | #3 |
| `ganaug/train_gan.py` | GAN training loop (DiffAugment-style translation, label smoothing), checkpoints, samples | #4 |
| `ganaug/augment.py`, `ganaug/explore.py` | Mixes real and synthetic images at controlled ratios; dataset overview figure | #5 |
| `ganaug/fid.py` | FID / KID of generated images (torch-fidelity) | #6 |
| `ganaug/experiments.py`, `ganaug/report.py` | All settings × seeds, comparison tables and figures | #7 |
| `run_all.sh`, `tests/test_pipeline.py`, `app.py`, `.github/` | End-to-end run, pipeline tests, demo web app, CI | #8 |
| `ganaug/demo.py`, `ganaug/demo_build.py`, `demo_assets/`, `tests/test_demo.py`, `e2e/` | Gradio demo helpers, demo weights/assets builder, helper tests, browser smoke test | revamp |
| `ganaug/export_web.py`, `tests/test_onnx.py`, `web/` | ONNX export (checked against PyTorch) and the static in-browser web demo | revamp |
| `report/` | LaTeX source (ELCVIA template), figures and the final PDF | #9 |
| `results/` | Every number and figure used in the report | |

## Setup

Python 3.10+; runs on CPU, no GPU needed (BreastMNIST end to end: about 1–2 hours on a laptop; PneumoniaMNIST: about 3 hours).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python verify_installation.py      # checks the installed packages
```

## Tests

```bash
pytest -q                          # 58 tests: dataset/leakage (#1), pipeline, Gradio helpers, ONNX vs PyTorch
pytest -q --cov=ganaug             # with coverage
pip install playwright && python -m pytest e2e   # starts app.py, clicks every tab in Google Chrome (desktop + 360 px)
ruff check .                       # lint

cd web
npm run lint && npm test           # ESLint + 16 Vitest tests (noise, resizing, sprites, scoring, results, UI)
npx playwright test                # builds for production, then clicks every tab in Google Chrome (desktop + 360 px):
                                   # generate and classify must produce output, with no page errors or console errors
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs all of these on every push and pull request: Python lint
and tests with coverage, the web demo's lint, unit tests and production build, the web Playwright test, and the Gradio
Playwright test with the released weights.

## Reproduce

```bash
bash run_all.sh                    # both datasets, end to end
```

or step by step:

```bash
python -m ganaug.explore                                        # dataset stats  -> results/dataset_*.{json,png}
python -m ganaug.train_gan  --dataset breastmnist --epochs 300 --early-epoch 30
python -m ganaug.fid        --dataset breastmnist               # -> results/breastmnist/fid.json
python -m ganaug.experiments --dataset breastmnist --seeds 0 1 2 3 4
python -m ganaug.report     --dataset breastmnist               # figures + results_table.{md,tex}
```

Data is downloaded automatically into `data/`; generator checkpoints go to `checkpoints/` (both git-ignored).

### GAN training runs and checkpoints

The GAN was trained twice with the same code, configuration and seed, on two different laptops:

| | Run 1 (Arjun) | Run 2 (Bhagwati) |
|---|---|---|
| Used for | Every number and figure in the report (FID, F1/AUC tables, all plots) | Reproducibility check (report §6.1) |
| Loss log | `results/<dataset>/report_run/gan_losses.csv` | `results/<dataset>/gan_losses.csv`, `gan_samples/` |
| Checkpoints | [checkpoints (report run)](https://drive.google.com/file/d/1JHWhWtQJ8be1L8MP2bBrhAI6I45mLU8O/view?usp=sharing) | shared in the team Drive |
| Final D loss (avg. last 10 % of epochs) | Breast 1.371 · Pneumonia 1.376 | Breast 1.377 · Pneumonia 1.377 |

Both runs reach the same balanced state (D(x) ≈ D(G(z)) ≈ 0.45). They are not bit-identical, because CPU
floating-point results differ slightly across machines and library versions. To reproduce the report's numbers without
retraining, unzip the report-run checkpoints into the repo root (`checkpoints/breastmnist/G_early.pt`, `G_final.pt`,
`checkpoints/pneumoniamnist/...`), then run `ganaug.fid`, `ganaug.experiments` and `ganaug.report`.

## Deploying the web demo (Vercel)

The web demo is a static Vite build; everything it needs (models, samples, figures) is committed under `web/`.
Import the repository in Vercel with **Root Directory `web`**. [`web/vercel.json`](web/vercel.json) sets the framework
(Vite), build command (`npm run build`), output (`dist`), long-lived caching for hashed assets and the models, and
security headers. No environment variables are needed.

## Roadmap

- Higher-resolution MedMNIST+ (64×64 / 128×128) with a StyleGAN2-ADA or diffusion generator.
- Filter synthetic images by classifier confidence before adding them.
- More seeds on PneumoniaMNIST (3 so far, CPU budget) for tighter confidence intervals.

## Team & Credits

This is Arjun Kadam's copy of the team repository
[Bhagwati23/GAN-medicalAugmentation](https://github.com/Bhagwati23/GAN-medicalAugmentation), with its full history.
The research, code and report are the team's joint work:

| Member | Work |
|---|---|
| Bhagwati ([@Bhagwati23](https://github.com/Bhagwati23)) | Repository owner; DCGAN architecture (#3) and GAN training (#4); team workflow, PR review and merges |
| Maneesh Sakhwar ([@manish404debug](https://github.com/manish404debug)) | Dataset preparation, exploration notebook and leakage tests (#1); FID / KID evaluation (#6) |
| Anand Singh ([@terminal-wizard](https://github.com/terminal-wizard)) | CNN baseline (#2); result comparison, figures and tables (#7) |
| Arjun Kadam ([@arjunkadampatil](https://github.com/arjunkadampatil)) | Augmentation pipeline (#5); integration and testing, CI and the demo app (#8); report (#9) |

**Added in this version (Arjun):**
- A static web demo (`web/`, React + Vite + Tailwind) that runs the GAN and both classifiers in the browser with
  ONNX Runtime Web: Generate, Spot the Fake with a score, side-by-side Classify with uploads, Results and a pipeline
  diagram; light/dark mode, works on a 360 px phone, Lighthouse 98–100.
- ONNX export of all eight demo models (opset 17, float32), tested against PyTorch within 1e-4.
- Gradio app redesign for local use, with its helpers moved to `ganaug/demo.py` and unit-tested.
- Demo classifiers and bundled demo assets (`ganaug/demo_build.py`), the weights as a GitHub release, and a Colab
  notebook to retrain everything.
- Playwright smoke tests in Chrome for both demos; CI with lint, tests, coverage, build and the browser tests; MIT license.

## License

[MIT](LICENSE) for the code. MedMNIST images (in `demo_assets/` and the figures) are CC BY 4.0, from Yang et al. (reference 3).

## References

1. A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with Deep Convolutional GANs.* ICLR 2016. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
2. M. Frid-Adar et al. *GAN-based Synthetic Medical Image Augmentation for Increased CNN Performance in Liver Lesion Classification.* Neurocomputing 2018. [arXiv:1803.01229](https://arxiv.org/abs/1803.01229)
3. J. Yang et al. *MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification.* Scientific Data 2023. [arXiv:2110.14795](https://arxiv.org/abs/2110.14795)
4. M. Mirza, S. Osindero. *Conditional Generative Adversarial Nets.* 2014. [arXiv:1411.1784](https://arxiv.org/abs/1411.1784)
5. S. Zhao et al. *Differentiable Augmentation for Data-Efficient GAN Training.* NeurIPS 2020. [arXiv:2006.10738](https://arxiv.org/abs/2006.10738)
6. M. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID).* NeurIPS 2017. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)
