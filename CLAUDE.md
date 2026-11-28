@AGENTS.md

## Claude Code notes

- This Mac (Apple M4, 16 GB) is for editing and light checks only. Whisper large-v3-turbo on MPS pushed it to 18 GB of swap. Whisper, training and generation run in Colab on the A100 (`notebooks/acapella_a100.ipynb`).
- `python3` is python.org's 3.14 with torch, torchaudio, librosa, soundfile and transformers installed. MMS emissions for all 41 songs are cached in `work/emissions/`, so `align.py` runs here without loading a model.
- On this Python, model downloads need `export SSL_CERT_FILE=$(python3 -m certifi)`.
