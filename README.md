# Kokoro-82M Text to Speech with ONNX Runtime

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20demo-blue)](https://huggingface.co/spaces/yakhyo/kokoro-onnx)
[![GitHub Stars](https://img.shields.io/github/stars/yakhyo/kokoro-onnx)](https://github.com/yakhyo/kokoro-onnx/stargazers)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Turn English text into speech with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0. It runs on a CPU and does not need PyTorch.

**[Try it in your browser](https://huggingface.co/spaces/yakhyo/kokoro-onnx)**

<div align="center">
  <img src="assets/gradio.png" width="100%" alt="Demo page with a text box, voice, speed and format settings, and an audio player">
</div>

## Features

- 28 English voices, 20 American and 8 British, each read with its own accent
- Reads numbers, prices, times and years, such as `$10.50`, `9:45` and `1999`
- Splits long text between sentences
- Works from Python, the command line, or a web page

## Installation

You need Python 3.10, 3.11 or 3.12.

```bash
git clone https://github.com/yakhyo/kokoro-onnx.git
cd kokoro-onnx
pip install -r requirements.txt
curl -fL -o weights/kokoro-v1.0-quant.onnx https://github.com/yakhyo/kokoro-onnx/releases/download/weights/kokoro-v1.0-quant.onnx
```

The last command downloads the default model. The voices are already in the [voices](voices) folder.

## Usage

### Command line

```bash
python main.py "Hello, how are you today?" --voice af_heart --speed 1.0 --output output.wav
```

### Python

```python
import soundfile as sf

from models import Kokoro

kokoro = Kokoro()
audio, sample_rate = kokoro.generate_audio('It costs $10.50.', voice='bf_emma')
sf.write('output.wav', audio, sample_rate)
```

Create `Kokoro()` once and reuse it, because loading it takes a few seconds. There is also a [notebook](example.ipynb).

### Web page

```bash
python app.py
```

Then open http://localhost:7860. MP3 output needs `ffmpeg`.

## Voices

The best voices come first in each row.

| Accent | Gender | Voices |
| ------ | ------ | ------ |
| American | Female | `af_heart`, `af_bella`, `af_nicole`, `af_aoede`, `af_kore`, `af_sarah`, `af_alloy`, `af_nova`, `af_sky`, `af_jessica`, `af_river` |
| American | Male | `am_fenrir`, `am_michael`, `am_puck`, `am_echo`, `am_eric`, `am_liam`, `am_onyx`, `am_santa`, `am_adam` |
| British | Female | `bf_emma`, `bf_isabella`, `bf_alice`, `bf_lily` |
| British | Male | `bm_fable`, `bm_george`, `bm_lewis`, `bm_daniel` |

The order follows the [grades from the model author](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md).

## Models

Put the models in the `weights` folder. The models and the voices come from [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/1939ad2a8e416c0acfeecc08a694d14ef25f2231).

| Model | Size | How to use it |
| ----- | ---- | ------------- |
| [kokoro-v1.0-quant.onnx](https://github.com/yakhyo/kokoro-onnx/releases/download/weights/kokoro-v1.0-quant.onnx), 8-bit (default) | 92 MB | `Kokoro()` |
| [kokoro-v1.0.onnx](https://github.com/yakhyo/kokoro-onnx/releases/download/weights/kokoro-v1.0.onnx), full precision | 326 MB | `Kokoro('weights/kokoro-v1.0.onnx')` |

## License

The code is under the [MIT License](LICENSE). The Kokoro-82M model is under the [Apache 2.0 License](https://huggingface.co/hexgrad/Kokoro-82M).

## Acknowledgments

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) and [misaki](https://github.com/hexgrad/misaki) by hexgrad
- [ONNX models](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) by onnx-community
