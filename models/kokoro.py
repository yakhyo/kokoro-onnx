import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from misaki import en, espeak

ROOT = Path(__file__).parent.parent
SAMPLE_RATE = 24_000
MAX_PHONEMES = 400  # the model takes 510, but voices start to rush above 400

# US female, US male, UK female, UK male, each with the best voices first
VOICES = [
    'af_heart', 'af_bella', 'af_nicole', 'af_aoede', 'af_kore', 'af_sarah', 'af_alloy', 'af_nova', 'af_sky',
    'af_jessica', 'af_river',
    'am_fenrir', 'am_michael', 'am_puck', 'am_echo', 'am_eric', 'am_liam', 'am_onyx', 'am_santa', 'am_adam',
    'bf_emma', 'bf_isabella', 'bf_alice', 'bf_lily',
    'bm_fable', 'bm_george', 'bm_lewis', 'bm_daniel',
]  # fmt: skip


def split_phonemes(parts: list[str]) -> list[str]:
    """Join words into chunks of at most MAX_PHONEMES, cut after a sentence, a clause, or a word."""
    chunks, start = [], 0
    while start < len(parts):
        end = start + 1
        size = len(parts[start])
        while end < len(parts) and size + len(parts[end]) <= MAX_PHONEMES:
            size += len(parts[end])
            end += 1
        if end < len(parts):
            for marks in ('.!?…', ':;', ',—'):
                cut = next((i for i in range(end, start, -1) if parts[i - 1].strip() in tuple(marks)), None)
                if cut:
                    end = cut
                    break
        chunks.append(''.join(parts[start:end]).strip()[:MAX_PHONEMES])
        start = end
    return [chunk for chunk in chunks if chunk]


class Kokoro:
    """Kokoro-82M v1.0 text to speech for English.

    Args:
        model_path: ONNX file. The README has the download links.
    """

    def __init__(self, model_path: str | Path = ROOT / 'weights/kokoro-v1.0-quant.onnx') -> None:
        options = ort.SessionOptions()
        # Hugging Face Spaces set CPU_CORES. ONNX Runtime would count all cores of the host machine.
        options.intra_op_num_threads = int(os.getenv('CPU_CORES', '0'))
        self.session = ort.InferenceSession(model_path, options, providers=['CPUExecutionProvider'])

        with open(ROOT / 'models/tokenizer.json', encoding='utf-8') as f:
            self.vocab = json.load(f)['model']['vocab']

        self.g2p = {
            accent: en.G2P(british=accent == 'b', fallback=espeak.EspeakFallback(british=accent == 'b'), unk='')
            for accent in 'ab'
        }

    def phonemize(self, text: str, voice: str) -> list[str]:
        """Convert text to phoneme chunks, in the accent of the voice."""
        _, tokens = self.g2p[voice[0]](text)
        return split_phonemes([(token.phonemes or '') + token.whitespace for token in tokens])

    def generate_audio(self, text: str, voice: str = 'af_heart', speed: float = 1.0) -> tuple[np.ndarray, int]:
        """Return the speech as float32 samples, and the sample rate."""
        if voice not in VOICES:
            raise ValueError(f'Unknown voice: {voice}')
        if not speed > 0:  # also catches NaN
            raise ValueError('The speed must be above 0.')
        chunks = self.phonemize(text, voice)
        if not chunks:
            raise ValueError('There is no text to read.')

        styles = np.fromfile(ROOT / f'voices/{voice}.bin', dtype=np.float32).reshape(-1, 1, 256)
        audio = []
        for chunk in chunks:
            ids = [self.vocab[p] for p in chunk if p in self.vocab]
            inputs = {
                'input_ids': np.array([[0, *ids, 0]], dtype=np.int64),
                'style': styles[len(ids) - 1],
                'speed': np.array([speed], dtype=np.float32),
            }
            audio.append(self.session.run(None, inputs)[0].squeeze())
        return np.concatenate(audio), SAMPLE_RATE
