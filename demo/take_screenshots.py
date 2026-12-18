"""Start the Streamlit app, drive it with a headless browser and save screenshots of the demo.
Usage: python demo/take_screenshots.py   (expects nothing else on port 8501)
"""
import subprocess, sys, time, os
from pathlib import Path
import urllib.request
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "demo/screenshots"; SHOTS.mkdir(parents=True, exist_ok=True)
PY = str(ROOT / ".venv/Scripts/python.exe")
env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONWARNINGS": "ignore"}
server = subprocess.Popen([PY, "-m", "streamlit", "run", str(ROOT / "app/streamlit_app.py"),
                           "--server.headless", "true", "--server.port", "8501",
                           "--browser.gatherUsageStats", "false", "--theme.base", "light"],
                          cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=2); break
        except Exception:
            time.sleep(1)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1.5)
        pg.goto("http://localhost:8501"); pg.wait_for_selector("text=Upload a JPG", timeout=120000)
        time.sleep(2); pg.screenshot(path=str(SHOTS / "01_home.png"), full_page=True)
        for k, (iid, mode) in enumerate([(133343, "describe"), (106281, "describe"), (474039, "story")]):
            pg.goto("http://localhost:8501"); pg.wait_for_selector("text=Upload a JPG", timeout=120000)
            time.sleep(1)
            if mode == "story":
                pg.get_by_text("Story", exact=True).click(); time.sleep(1)
            fn = next((ROOT / "data/images").glob(f"{iid:012d}.jpg"))
            pg.locator("input[type=file]").set_input_files(str(fn))
            pg.wait_for_selector("text=Narration", timeout=600000)
            pg.wait_for_selector("[data-testid=stMetric]", timeout=600000)
            time.sleep(3)
            pg.screenshot(path=str(SHOTS / f"{k + 2:02d}_{mode}_{iid}.png"), full_page=True)
            print("shot", iid, mode, flush=True)
        b.close()
finally:
    server.terminate()
