<div align="center">

# SONAFORGE

**将本地电子书（EPUB / TXT）转为多角色有声书的开源本地引擎**

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11+-18181b?style=flat-square&logo=python&logoColor=f2efe9" alt="Python" height="20" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Backend-18181b?style=flat-square&logo=fastapi&logoColor=f2efe9" alt="FastAPI" height="20" /></a>
  <a href="https://github.com/QwenLM/Qwen3-TTS"><img src="https://img.shields.io/badge/TTS-Qwen3--TTS%201.7B-18181b?style=flat-square" alt="Qwen3-TTS" height="20" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Non--Commercial%201.0-e86a2c?style=flat-square" alt="License" height="20" /></a>
</p>

[English](./README_EN.md) · [演示试听](#演示试听) · [架构流程](#系统架构) · [快速开始](#快速开始) · [版权与免责声明](#版权与免责声明)

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/screenshots/console-zh-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/screenshots/console-zh-light.png" />
  <img alt="SONAFORGE Console Studio" src="./assets/screenshots/console-zh-light.png" width="100%" />
</picture>

## 简介

**SONAFORGE（声锻）** 是一套运行在本地设备上的多角色有声书生成引擎与双语双风格 Web 工作台（内置 **工业触觉母带台 `Console`** 与 **极简纯白声学棚 `Alabaster`** 一键切换）。

导入本地 `.epub` 或 `.txt` 电子书后，系统会自动完成章节解析与长章切分、大语言模型剧本拆分与情绪标注、本地多音色语音合成与声纹一致性校验，以及 7 大题材背景配乐混音，并在浏览器内提供带同步台词的播放与角色换声管理。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/screenshots/alabaster-zh-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/screenshots/alabaster-zh-light.png" />
  <img alt="SONAFORGE Alabaster Studio" src="./assets/screenshots/alabaster-zh-light.png" width="100%" />
</picture>

## 演示试听

以下为引擎生成的 1 分钟短篇演示《孤城雪夜》（包含片头、旁白、双角色对话、正片背景配乐与落幕收尾）：

> [!TIP]
> 点击下方播放器可直接在线试听动态声波演示，或直接下载音频文件 [assets/demo_gucheng_xueye.mp3](./assets/demo_gucheng_xueye.mp3)。

https://github.com/user-attachments/assets/f953b080-ffde-4679-8bd5-4a8ee7771465

<details>
<summary>展开查看本段演示的剧本分镜与配乐配置</summary>

- **题材配乐包**：`wuxia_xianxia`（片头 *Gustav Sting* / 正片 *Morgana Rides* / 落幕 *Asian Drums*）
- **旁白**：`narrator_yunjian`（云健）
- **白霜**：`female_bright`（清璃，CustomVoice）
- **沈寒衣**：`male_young_hero`（林澈，VoiceDesign）

</details>

## 系统架构

```mermaid
flowchart LR
    A["EPUB / TXT 导入"] --> B["两阶段智能切章<br/>≤ 6,000 字/章 · 封面提取"]
    B --> C["LLM 剧本导演<br/>OpenAI 兼容接口 · 跨章记忆"]
    C --> D["多音色语音合成<br/>macOS MLX / Windows CUDA"]
    D --> E["3D-Speaker 声纹校验<br/>512 维余弦相似度防漂移"]
    E --> F["7 题材 × 6 情绪混音<br/>Voice-Pocket EQ · -19 LUFS"]
    F --> G["本地 Web 工作台<br/>同步台词 · 角色换声 · 队列取消"]
```

## 核心特性

- **两阶段章节解析**：自动识别 EPUB/TXT 卷内章节标题，对超过 6,000 字的单章进行均匀切分并提取原书封面。
- **OpenAI 兼容剧本导演**：分离旁白与角色对话、合并人物别名并标注情绪与章节基调，支持跨章尾句上下文衔接与角色音色锁定。
- **双模型本地合成与云端 API 一键切换**：默认本地结合 `Qwen3-TTS 1.7B CustomVoice` 与 `VoiceDesign`（配合 `3D-Speaker` 声纹校验），也支持通过 `TTS_BACKEND=api` 或 `PUT /api/settings` 运行时切换至云端 TTS API（兼容 OpenAI `/v1/audio/speech` 与阿里云百炼 DashScope Qwen-TTS），零显卡占用且更好应对生僻字与古籍读音。
- **跨平台松散耦合推理**：内置 `MLX`（macOS Apple Silicon）、`CUDA`（Windows / Linux NVIDIA 显卡）与 `API`（云端语音接口）三套独立后端，通过 `TTS_BACKEND=auto` 自动选择，并支持 TTS 层生僻字/古人名读音映射词典（不影响显示台词）。
- **7 大题材原声配乐混音**：支持仙侠武侠、西方魔幻、惊悚悬疑、科幻未来、言情治愈、都市日常、历史权谋，内置人声频段避让均衡（`-3.5dB @ 1200Hz`）与人声动态闪避。
- **零构建本地工作台**：支持中英文一键切换、任务队列随时取消、角色音色在线试听覆写与同步滚动台词跳转播放。

## 模型与技术栈

| 模块 | 模型 / 组件 | 说明 |
| :--- | :--- | :--- |
| 剧本导演 LLM | OpenAI 兼容接口（默认 `glm-5-3-flash-260828`） | 角色建档、说话人归属、情绪标注；自动适配方舟 Responses API 与标准 Chat Completions（DeepSeek / Qwen / vLLM / OpenAI），可用 `LLM_API_MODE` 显式指定 |
| 本地 TTS（macOS） | `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit`<br>`mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit` | 通过 `mlx-audio` 在 Apple Silicon 本地运行 |
| 本地 TTS（Windows / Linux） | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`<br>`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 通过官方 `qwen-tts` 在 NVIDIA CUDA 本地运行 |
| 声纹一致性校验 | 阿里 3D-Speaker ERes2Net (`sherpa-onnx`) | 512 维中文神经声纹提取与相似度比对；缺少 `backend/models/sv_zh_cn.onnx` 时支持自动下载与平滑降级 |
| 后端与音频处理 | `FastAPI` · `SQLite` · `FFmpeg` · `edge-tts` | 本地任务队列、音频流、响度标准化与静态前端托管 |

<details>
<summary>展开查看 7 大题材配乐包清单（CC-BY 4.0）</summary>

| 题材 ID | 名称 | 默认旁白 | 曲目数 |
| :--- | :--- | :--- | :--- |
| `wuxia_xianxia` | 仙侠武侠 | `narrator_yunjian` | 6 情绪 + 专属片头/落幕 |
| `western_fantasy` | 西方魔幻 | `narrator_yunjian` | 6 情绪 + 专属片头/落幕 |
| `horror_suspense` | 惊悚悬疑 | `narrator_suspense` | 6 情绪 + 专属片头/落幕 |
| `scifi_cyber` | 科幻未来 | `narrator_yunjian` | 6 情绪 + 专属片头/落幕 |
| `romance_female` | 言情治愈 | `narrator_warm_female` | 6 情绪 + 专属片头/落幕 |
| `slice_of_life` | 都市日常 | `narrator_yunjian` | 6 情绪 + 专属片头/落幕 |
| `history_war` | 历史权谋 | `narrator_yunjian` | 6 情绪 + 专属片头/落幕 |

所有配乐均来自 Kevin MacLeod ([incompetech.com](https://incompetech.com))，遵循 CC-BY 4.0 协议。

</details>

## 快速开始

### 环境要求

- **通用依赖**：Python `3.11+`、`ffmpeg`（已加入系统 `PATH`）、任意 OpenAI 兼容大模型 API Key
- **macOS**：Apple Silicon（M1–M4），建议 **16 GB 及以上统一内存**
- **Windows / Linux**：支持 CUDA 12.x 的 NVIDIA 显卡（建议 **8 GB 及以上显存**）与 16 GB 系统内存

### 安装与运行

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

# 请先按本地 CUDA 版本安装 PyTorch: https://pytorch.org/get-started/locally/
pip install -r requirements-windows.txt
cp .env.example .env
```

</details>

编辑 `backend/.env`，填入你的 `ARK_API_KEY`（或任意 OpenAI 兼容接口的 `ARK_BASE_URL`、`ARK_MODEL`）。

拉取并标准化 7 大题材配乐包（可选，推荐）：

```bash
cd ..
python3 scripts/fetch_bgm.py
```

启动本地服务并在浏览器打开 **http://127.0.0.1:8000**：

```bash
cd backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

> [!NOTE]
> 仓库已包含编译好的前端静态产物 `web/dist`，直接启动后端即可使用，无需安装 Node.js。如需二次开发前端界面，可在 `web/` 目录执行 `npm install && npm run dev`。
>
> 如需快速体验完整流程，可直接上传仓库自带的公版古典名著样书节选 [`samples/sanguo_ch1_10.txt`](./samples/sanguo_ch1_10.txt)（《三国演义》第一回至第十回，来源 Project Gutenberg #23950 公版文本）。

## 版权与免责声明

> [!WARNING]
> 请在使用本项目前仔细阅读以下条款。继续下载、运行或修改本软件即视为您完全理解并同意以下声明。

1. **仅限个人学习与非商业娱乐**：本项目仅用于个人技术研究、学习交流与非商业娱乐用途。本仓库不包含、不提供、亦不索引任何受版权保护的小说或电子书文件。
2. **使用者独立承担内容合规责任**：用户自行导入本软件的任何电子书文本、生成的音频文件及其后续处理行为，均由用户本人独立承担全部法律责任。严禁将本软件用于侵犯第三方著作权、邻接权、声音权或其他合法权益的用途，亦严禁未经权利人许可对生成音频进行公开发布、付费分发或商业运营。
3. **免责条款**：因用户违反法律法规或上述约定、使用本软件处理受版权保护材料或分发生成音频所引起的任何版权纠纷、商业纠纷、索赔或法律后果，均由使用者自行承担，与本项目作者及贡献者无关。
4. **授权边界**：本项目采用 [SONAFORGE Non-Commercial Source-Available License v1.0](./LICENSE)。允许个人免费学习、运行和修改（须保留原作者署名与协议文件）；未经作者书面授权，禁止任何形式的商业使用、闭源套壳售卖、SaaS 托管或批量生产商用有声书。商业授权请通过 GitHub Issues 联系作者。

## 致谢

- 背景音乐：Kevin MacLeod ([incompetech.com](https://incompetech.com))，CC-BY 4.0
- 语音与声纹模型：[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)、MLX Community (`mlx-audio`)、3D-Speaker (`sherpa-onnx`)
- 前端交互组件：GSAP、React Bits
