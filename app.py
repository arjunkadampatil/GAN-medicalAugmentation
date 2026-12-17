"""Interactive demo: generate synthetic scans, play Spot the Fake, classify a test image with two models side by side,
browse the results and see how the pipeline works.

    python -m ganaug.demo_build   (once: demo classifiers + demo_assets/; the app downloads weights if missing)
    python app.py                 -> http://127.0.0.1:7860

CPU only. Research / education demo, not a medical device.
"""
import gradio as gr

from ganaug import demo as d
from ganaug.config import DATASETS

d.ensure_weights()
EXAMPLES = sorted(str(p) for p in (d.ASSETS / "examples").glob("*.png"))

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,  # indigo-600 = #4F46E5
    secondary_hue=gr.themes.colors.cyan,  # cyan-500 = #06B6D4
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    block_radius="12px", button_large_radius="12px", button_medium_radius="12px", button_small_radius="12px",
    input_radius="12px", container_radius="12px",
    button_primary_background_fill="#4F46E5", button_primary_background_fill_hover="#4338CA",
    button_primary_background_fill_dark="#4F46E5", button_primary_background_fill_hover_dark="#6366F1",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#FFFFFF",
    color_accent="*primary_600",
)

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&display=swap">'
        '<meta name="description" content="Does synthetic data help? Class-conditional DCGAN augmentation for small '
        'MedMNIST datasets: generate scans, spot the fake, and compare classifiers.">')

CSS = """
.gradio-container {max-width: 1120px !important; margin: 0 auto;}
h1, h2, h3, .hero h1 {font-family: 'Plus Jakarta Sans', Inter, sans-serif;}
.hero {padding: 24px 28px; border-radius: 12px; color: #fff; background: linear-gradient(120deg, #312E81 0%, #4F46E5 55%, #0E7490 100%);}
.hero h1 {font-size: clamp(1.5rem, 4vw, 2.1rem); margin: 0 0 6px; color: #fff; font-weight: 800;}
.hero p {margin: 0; font-size: 1rem; color: #EEF2FF; max-width: 62ch;}
.chips {margin-top: 12px; display: flex; flex-wrap: wrap; gap: 6px;}
.chip {padding: 3px 10px; border-radius: 999px; background: rgba(255,255,255,.16); font-size: .8rem; color: #fff;}
.finding {border-left: 4px solid #06B6D4; padding: 10px 14px; border-radius: 12px; background: var(--block-background-fill);}
.keytable table, #results-table table {display: block; width: 0; min-width: 100%; overflow-x: auto; white-space: nowrap; font-size: .9rem;}
.flow {display: flex; align-items: stretch; gap: 6px;}
.flow .node {flex: 1 1 0; min-width: 0; border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px;
             background: var(--block-background-fill);}
.flow .node b {display: block; margin-bottom: 4px; color: var(--color-accent);}
.flow .arrow {align-self: center; color: #06B6D4; font-size: 1.4rem;}
.flow .node.gan {border-color: #4F46E5;}
#gallery .grid-container {grid-template-columns: repeat(auto-fill, minmax(72px, 112px)) !important;}
.footer {text-align: center; font-size: .85rem; color: var(--body-text-color-subdued);}
@media (max-width: 900px) {.flow {flex-direction: column;} .flow .arrow {transform: rotate(90deg);}}
@media (max-width: 640px) {.hero {padding: 16px;} .hero p {font-size: .9rem;} .chip {font-size: .72rem;}}
"""

HERO = """
<div class='hero'>
  <h1>Does Synthetic Data Help?</h1>
  <p>A class-conditional DCGAN draws extra training images for two small medical datasets. Does adding them
     make a CNN classifier better? Generate scans, try to spot the fake, and compare two models yourself.</p>
  <div class='chips'><span class='chip'>MedMNIST v2 · 28×28</span><span class='chip'>Conditional DCGAN</span>
    <span class='chip'>FID · KID · memorisation check</span><span class='chip'>9 settings × 3–5 seeds</span>
    <span class='chip'>Runs on CPU</span></div>
</div>
"""

FINDING = ("<div class='finding'><b>Honest finding:</b> GAN images did <b>not</b> raise macro F1 on either dataset "
           "(no change was statistically significant). Adding +200% GAN images gave the best ROC-AUC on both, by a "
           "small margin, and plain flip/shift augmentation was as good or better on BreastMNIST.</div>")

FLOW = """
<div class='flow' role='list' aria-label='Pipeline'>
  <div class='node' role='listitem'><b>1 · Real data</b>MedMNIST official train / val / test splits. The test split is never used for training.</div>
  <div class='arrow' aria-hidden='true'>→</div>
  <div class='node gan' role='listitem'><b>2 · Conditional DCGAN</b>Noise + class label → 28×28 image. Trained on the train split only.</div>
  <div class='arrow' aria-hidden='true'>→</div>
  <div class='node' role='listitem'><b>3 · Quality check</b>FID / KID against a real-vs-real floor, plus a nearest-neighbour memorisation test.</div>
  <div class='arrow' aria-hidden='true'>→</div>
  <div class='node gan' role='listitem'><b>4 · Augment</b>Add +50 / 100 / 200% synthetic images (class ratio kept) or balance the classes.</div>
  <div class='arrow' aria-hidden='true'>→</div>
  <div class='node' role='listitem'><b>5 · Classify</b>Same CNN in every setting; best epoch by validation AUC; several seeds.</div>
  <div class='arrow' aria-hidden='true'>→</div>
  <div class='node' role='listitem'><b>6 · Compare</b>Accuracy, macro F1, AUC and Welch t-tests on the same real test set.</div>
</div>
"""

with gr.Blocks(title="Does Synthetic Data Help? · GAN augmentation demo") as demo:
    gr.HTML(HERO)
    with gr.Accordion("Key results (from results/)", open=True):
        gr.Markdown(d.key_results(), elem_classes="keytable")
        gr.HTML(FINDING)
    dataset = gr.Dropdown([(d.PRETTY[k], k) for k in DATASETS], value=DATASETS[0], label="Dataset")

    with gr.Tab("Generate"):
        with gr.Row():
            cls = gr.Dropdown(d.class_names(DATASETS[0]), value=d.class_names(DATASETS[0])[0], label="Class", min_width=150)
            quality = gr.Radio([("Final generator", "final"), ("Early generator (10% trained)", "early")],
                               value="final", label="Generator checkpoint", min_width=220)
        with gr.Row():
            n = gr.Slider(4, 32, value=16, step=4, label="How many images", min_width=150)
            seed = gr.Number(value=7, label="Seed", precision=0, min_width=100)
        with gr.Row():
            gen_btn = gr.Button("Generate", variant="primary")
            walk_btn = gr.Button("Latent walk (z₀ → z₁)")
        gallery = gr.Gallery(d.generate_images(DATASETS[0], d.class_names(DATASETS[0])[0], "final", 16, 7), elem_id="gallery", label="Synthetic images", columns=4, height="auto", format="png")
        walk = gr.Image(d.latent_walk(DATASETS[0], d.class_names(DATASETS[0])[0], 7), elem_id="walk", label="Latent walk: a smooth change means the GAN learned a distribution, not copies", format="png")
        gen_btn.click(d.generate_images, [dataset, cls, quality, n, seed], gallery)
        walk_btn.click(d.latent_walk, [dataset, cls, seed], walk)

    with gr.Tab("Spot the Fake"):
        gr.Markdown("One image is a **real scan** from the training set, the other was **drawn by the GAN**. Which is real?")
        state = gr.State(d.new_game())
        prompt = gr.Markdown()
        with gr.Row():
            left = gr.Image(elem_id="left", label="Left", height=260, format="png", interactive=False, min_width=140)
            right = gr.Image(elem_id="right", label="Right", height=260, format="png", interactive=False, min_width=140)
        with gr.Row():
            pick_left = gr.Button("Left is real")
            pick_right = gr.Button("Right is real")
            round_btn = gr.Button("New round", variant="primary")
        verdict = gr.Markdown(d.score_text(d.new_game()), elem_id="verdict")
        round_btn.click(d.new_round, [dataset, state], [left, right, prompt, state])
        pick_left.click(lambda s: d.answer(True, s), state, [verdict, state])
        pick_right.click(lambda s: d.answer(False, s), state, [verdict, state])

    with gr.Tab("Classify"):
        gr.Markdown("The same real **test** image goes through two CNNs that differ **only in their training data**.")
        with gr.Row():
            with gr.Column(min_width=260):
                img = gr.Image(label="Test image (pick an example, a random one, or upload)", image_mode="L", height=260)
                pick_btn = gr.Button("Random test image")
                truth = gr.Markdown()
                gr.Examples(EXAMPLES, inputs=img, label="Examples (real test images; file name = true class)")
            with gr.Column(min_width=260):
                clf_btn = gr.Button("Classify with both models", variant="primary")
                with gr.Row():
                    out_a = gr.Label(elem_id="out-a", label=d.MODELS["real"], num_top_classes=2, min_width=160)
                    out_b = gr.Label(elem_id="out-b", label=d.MODELS["gan_final_100"], num_top_classes=2, min_width=160)
                gr.Markdown("Pick the dataset that matches the image. Both models use seed 0; the full study averages over seeds.")
        pick_btn.click(d.random_test_image, dataset, [img, truth])
        clf_btn.click(d.classify, [dataset, img], [out_a, out_b])

    with gr.Tab("Results"):
        table = gr.Markdown(d.results_view(DATASETS[0])[0], elem_id="results-table")
        figs = gr.Gallery(d.results_view(DATASETS[0])[1], elem_id="figs", label="Figures", columns=2, height="auto")

    with gr.Tab("How it works"):
        gr.HTML(FLOW)
        gr.Markdown(
            "**Generator:** noise z (100) + class embedding (50) → FC → 256×7×7 → two transposed convs → 1×28×28 (tanh), "
            "about 2.56 M parameters. **Classifier:** 3 VGG-style blocks + global average pooling, about 0.29 M parameters.\n\n"
            "Code: `ganaug/` (one module per step) · full reproduction: `bash run_all.sh` · tests: `pytest -q`")

    def on_dataset(name):
        names = d.class_names(name)
        table_md, figures = d.results_view(name)
        return gr.Dropdown(choices=names, value=names[0]), table_md, figures

    dataset.change(on_dataset, dataset, [cls, table, figs])
    demo.load(d.new_round, [dataset, state], [left, right, prompt, state])
    gr.HTML("<div class='footer'>Research and education demo, not a medical device · Deep Learning course project P33, "
            "Team 33, Sitare University · MedMNIST (CC BY 4.0)</div>")

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=["gradio"])
