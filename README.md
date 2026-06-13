# Pothole Detection — Run instructions

Follow these steps (zsh) to run the Streamlit app locally.

1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Upgrade pip and install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Note: `ultralytics` will pull PyTorch. If you need GPU support, install a compatible `torch` first per https://pytorch.org.

3) Run the Streamlit app

```bash
streamlit run weights/app.py
```

4) Open the app

Streamlit will print a local URL (usually http://localhost:8501). Open it in your browser.

Troubleshooting
- If OpenCV webcam access fails on macOS, ensure your terminal has camera permission in System Preferences -> Security & Privacy.
- If `ultralytics` errors about torch, install a matching torch wheel for your OS/Python.
