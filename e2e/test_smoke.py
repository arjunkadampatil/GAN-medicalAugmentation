"""Smoke test: starts app.py and clicks through every tab in real Chrome; fails on any page or console error.

    python -m pytest e2e      (needs the demo weights in checkpoints/ and Google Chrome)
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PORT = os.environ.get("E2E_PORT", "7861")
URL = f"http://127.0.0.1:{PORT}"


@pytest.fixture(scope="module")
def server():
    env = {**os.environ, "GRADIO_SERVER_PORT": PORT, "GRADIO_ANALYTICS_ENABLED": "False"}
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env=env)
    start = time.time()
    while True:
        try:
            urllib.request.urlopen(URL, timeout=2)
            break
        except OSError:
            assert proc.poll() is None, "app.py exited during startup"
            assert time.time() - start < 60, "app.py did not start within 60 s"
            time.sleep(0.5)
    print(f"startup: {time.time() - start:.1f} s")
    yield
    proc.terminate()
    proc.wait(timeout=10)


def open_tab(page, name):  # on narrow screens Gradio moves tabs that do not fit into a "More tabs" menu
    tab = page.get_by_role("tab", name=name)
    more = page.get_by_role("button", name="More tabs")
    expect(tab.or_(more).first).to_be_visible()  # wait until Gradio has laid out the tab bar
    if tab.count():
        tab.click()
    else:
        page.get_by_role("button", name="More tabs").click()
        page.locator(".overflow-dropdown button", has_text=name).click()
    expect(page.get_by_role("tab", name=name)).to_have_attribute("aria-selected", "true")


@pytest.mark.parametrize("viewport", [{"width": 1280, "height": 900}, {"width": 360, "height": 740}], ids=["desktop", "mobile"])
def test_every_tab_works_without_errors(server, viewport):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=viewport)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
        page.goto(URL)
        expect(page.get_by_role("heading", name="Does Synthetic Data Help?")).to_be_visible(timeout=30_000)
        expect(page.get_by_text("Honest finding")).to_be_visible()

        open_tab(page, "Generate")
        page.get_by_role("button", name="Generate", exact=True).click()
        expect(page.locator("#gallery img")).to_have_count(16, timeout=30_000)
        page.get_by_role("button", name="Latent walk").click()
        expect(page.locator("#walk img")).to_be_visible(timeout=30_000)

        open_tab(page, "Spot the Fake")
        page.get_by_role("button", name="New round").click()
        expect(page.get_by_text("Which one is the real scan?")).to_be_visible(timeout=30_000)
        expect(page.locator("#left img")).to_be_visible()
        expect(page.locator("#right img")).to_be_visible()
        page.get_by_role("button", name="Left is real").click()
        expect(page.locator("#verdict")).to_contain_text("/ 1", timeout=30_000)

        open_tab(page, "Classify")
        page.get_by_role("button", name="Random test image").click()
        expect(page.get_by_text("Ground truth:")).to_be_visible(timeout=30_000)
        page.get_by_role("button", name="Classify with both models").click()
        expect(page.locator("#out-a")).to_contain_text("%", timeout=30_000)
        expect(page.locator("#out-b")).to_contain_text("%")

        open_tab(page, "Results")
        expect(page.locator("#results-table")).to_contain_text("GAN class balancing")
        expect(page.locator("#figs img").first).to_be_visible()

        open_tab(page, "How it works")
        expect(page.get_by_text("Conditional DCGAN").first).to_be_visible()

        page.get_by_label("Dataset").first.click()
        page.get_by_role("option", name="PneumoniaMNIST · chest X-ray").click()
        open_tab(page, "Generate")
        page.get_by_role("button", name="Generate", exact=True).click()
        expect(page.locator("#gallery img")).to_have_count(16, timeout=30_000)

        assert page.evaluate("document.documentElement.scrollWidth") <= viewport["width"] + 1, "horizontal overflow"
        browser.close()
    assert not errors, "\n".join(errors)
