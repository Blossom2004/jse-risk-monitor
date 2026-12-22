# AFRISK · JSE Risk Monitor — defence application

Run it (macOS / Linux; on Windows use `.venv\Scripts\activate`):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens at http://localhost:8501. Works offline: fonts, data and screenshots are bundled.

- **Pages** (top bar, teacher's order): Home · Subject · Data · Analysis · Processing · Machine learning · Deployment · Services · Dashboard · Inference · Monitoring · MLOps · Evidence.
- **Presentation mode** (toggle top right, or *Start the tour* on Home): larger text, no sidebar, page counter, Next / Previous.
- **Same numbers as Fabric**: `model.py` is the training code of the notebooks; HAR is selected (validation QLIKE −7.3224) and forecasts 40.85 %.
- **Tests**: `python -m pip install pytest && python -m pytest -q tests` (also run by `.github/workflows/ci.yml`).
- `screenshots/` shows every page at 1600 × 900; `DEMO_SCRIPT.md` is the 2-minute live demo.

Layout: `app.py` (shell and navigation) · `pages/` (one file per page) · `components/` (theme, layout, data, page registry) · `model.py` · `services.py` · `data/` · `assets/evidence/` · `static/fonts/`.
