<div align="center">

# SONAFORGE

**Open-Source Local Multi-Voice Audiobook Engine for EPUB and TXT**

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11+-18181b?style=flat-square&logo=python&logoColor=f2efe9" alt="Python" height="20" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Backend-18181b?style=flat-square&logo=fastapi&logoColor=f2efe9" alt="FastAPI" height="20" /></a>
  <a href="https://github.com/QwenLM/Qwen3-TTS"><img src="https://img.shields.io/badge/TTS-Qwen3--TTS%201.7B-18181b?style=flat-square" alt="Qwen3-TTS" height="20" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Non--Commercial%201.0-e86a2c?style=flat-square" alt="License" height="20" /></a>
</p>

[中文文档](./README.md) · [Audio Demo](#audio-demo) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Disclaimer](#copyright-and-disclaimer)

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/screenshots/console-en-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/screenshots/console-en-light.png" />
  <img alt="SONAFORGE Console Studio" src="./assets/screenshots/console-en-light.png" width="100%" />
</picture>

## Overview

**SONAFORGE** is a local multi-voice audiobook generation engine paired with a bilingual (EN/ZH), dual-theme web studio featuring one-click switching between **Tactile Mastering Console (`Console`)** and **Alabaster Pro Studio (`Alabaster`)**.

Import any local `.epub` or `.txt` file to run an automated four-stage pipeline on your own machine: smart chapter parsing and splitting, LLM script direction and emotion tagging, local multi-voice TTS synthesis with voiceprint verification, and 7-genre background music mixing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/screenshots/alabaster-en-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/screenshots/alabaster-en-light.png" />
  <img alt="SONAFORGE Alabaster Studio" src="./assets/screenshots/alabaster-en-light.png" width="100%" />
</picture>

## Audio Demo

Listen to a 1-minute sample (*Gucheng Xueye*) rendered directly by SONAFORGE with intro music, narration, two-character dialogue, background score, and outro:

> [!TIP]
> Play the waveform preview below or download the audio directly at [assets/demo_gucheng_xueye.mp3](./assets/demo_gucheng_xueye.mp3).

https://github.com/user-attachments/assets/f953b080-ffde-4679-8bd5-4a8ee7771465

<details>
<summary>View cast and audio mix metadata for this demo</summary>

- **Genre Pack**: `wuxia_xianxia` (Intro: *Gustav Sting* / Body: *Morgana Rides* / Outro: *Asian Drums*)
- **Narrator**: `narrator_yunjian`
- **Female Lead**: `female_bright` (CustomVoice)
- **Male Lead**: `male_young_hero` (VoiceDesign)

</details>

## Architecture

```mermaid
flowchart LR
    A["EPUB / TXT Input"] --> B["Two-Stage Parser<br/>Max 6,000 chars · Cover Extract"]
    B --> C["LLM Script Director<br/>OpenAI-Compatible · Cross-Chapter Context"]
    C --> D["Multi-Voice TTS<br/>macOS MLX / Windows CUDA"]
    D --> E["3D-Speaker Verification<br/>512-dim Embedding Consistency"]
    E --> F["7-Genre BGM Mixing<br/>Vocal-Pocket EQ · -19 LUFS"]
    F --> G["Local Web Studio<br/>Synced Script · Cast Override · Cancel Queue"]
```

## Key Features

- **Two-Stage Smart Parser**: Restores internal EPUB/TXT headings, evenly splits chapters over 6,000 characters, and extracts embedded book covers.
- **OpenAI-Compatible LLM Director**: Separates narration from dialogue, merges character aliases, tags emotions and chapter mood, and preserves cross-chapter context.
- **Dual Local Qwen3-TTS 1.7B + Cloud TTS API Switch**: Pairs `CustomVoice` and `VoiceDesign` with `3D-Speaker` voiceprint verification locally, or switches via `TTS_BACKEND=api` / `PUT /api/settings` to Cloud TTS APIs (OpenAI `/v1/audio/speech` or Alibaba DashScope Qwen-TTS) for zero-VRAM execution and stronger rare-character pronunciation.
- **Cross-Platform Loose-Coupled Backends**: Supports `MLX` (macOS Apple Silicon), `CUDA` (Windows / Linux NVIDIA GPUs), and `API` (cloud TTS) via `TTS_BACKEND=auto`, plus a TTS-only classical/rare-character pronunciation lexicon.
- **7 Genres × 6 Moods Mixing**: 42 CC-BY 4.0 tracks processed with vocal-pocket EQ (`-3.5dB @ 1200Hz`), `-19 LUFS` normalization, and dynamic voice ducking.
- **Zero-Build Local Web Studio**: Prebuilt static UI hosted by FastAPI with EN/ZH toggle, cancellable job queue, voice auditioning, and click-to-seek synchronized script lines.

## Models and Stack

| Layer | Model / Library | Notes |
| :--- | :--- | :--- |
| Script Director | OpenAI-compatible LLM (default `glm-5-3-flash-260828`) | Speaker attribution, emotion tagging; auto-routes between Ark Responses API and standard Chat Completions (DeepSeek, Qwen, vLLM, OpenAI), overridable via `LLM_API_MODE` |
| Local TTS (macOS) | `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit`<br>`mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit` | Runs on Apple Silicon via `mlx-audio` |
| Local TTS (Windows / Linux) | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`<br>`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Runs on NVIDIA CUDA via official `qwen-tts` |
| Voiceprint Check | 3D-Speaker ERes2Net (`sherpa-onnx`) | 512-dim speaker embedding consistency verification; auto-downloads `sv_zh_cn.onnx` when missing with graceful fallback if unavailable |
| Server and Audio | `FastAPI` · `SQLite` · `FFmpeg` · `edge-tts` | Local job queue, audio streaming, loudness normalization |

## Quick Start

### Prerequisites

- Python `3.11+`, `ffmpeg` in `PATH`, and an OpenAI-compatible LLM API key
- **macOS**: Apple Silicon (M1–M4), **16 GB+ unified memory** recommended
- **Windows / Linux**: NVIDIA GPU with CUDA 12.x (**8 GB+ VRAM** recommended) and 16 GB+ RAM

### Setup

```bash
git clone https://github.com/LyuMingyi/sonaforge.git
cd sonaforge/backend
```

<details open>
<summary><strong>macOS (Apple Silicon / MLX)</strong></summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mac.txt
cp .env.example .env
```

</details>

<details>
<summary><strong>Windows / Linux (NVIDIA CUDA)</strong></summary>

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate

# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements-windows.txt
cp .env.example .env
```

</details>

Edit `backend/.env` with your `ARK_API_KEY` (or any OpenAI-compatible `ARK_BASE_URL` and `ARK_MODEL`).

Download and normalize the 7-genre CC-BY 4.0 BGM packs (optional, recommended):

```bash
cd ..
python3 scripts/fetch_bgm.py
```

Start the local server and open **http://127.0.0.1:8000**:

```bash
cd backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

> [!NOTE]
> Prebuilt static assets live in `web/dist`, so Node.js is not required to run the studio. For frontend development, run `npm install && npm run dev` inside `web/`.
>
> For a quick end-to-end test, import the bundled public-domain sample [`samples/sanguo_ch1_10.txt`](./samples/sanguo_ch1_10.txt) (*Romance of the Three Kingdoms*, Ch. 1–10 in Simplified Chinese, adapted from Project Gutenberg #23950).

## Copyright and Disclaimer

> [!WARNING]
> Please read the following terms carefully before using this software.

1. **Personal and Non-Commercial Use Only**: SONAFORGE is intended solely for personal entertainment, learning, and non-commercial research. It does not include or distribute any copyrighted books.
2. **User Responsibility**: Users are solely responsible for ensuring that all imported texts and generated audio comply with applicable copyright, voice-rights, and local laws. Unauthorized public distribution or commercial exploitation of generated audiobooks is strictly prohibited.
3. **Limitation of Liability**: The author and contributors assume zero liability for any copyright disputes, commercial disputes, or legal consequences arising from user-imported materials or generated audio.
4. **License**: Licensed under the [SONAFORGE Non-Commercial Source-Available License v1.0](./LICENSE). Free for personal and non-commercial use with attribution; commercial use, resale, paid hosting, or commercial audiobook production requires written authorization from the author.

## Credits

- Music: Kevin MacLeod ([incompetech.com](https://incompetech.com)), licensed under CC-BY 4.0
- Models: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), MLX Community (`mlx-audio`), 3D-Speaker (`sherpa-onnx`)
- UI Motion: GSAP, React Bits
