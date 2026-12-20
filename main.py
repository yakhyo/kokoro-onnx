import argparse

import soundfile as sf

from models import VOICES, Kokoro


def main():
    parser = argparse.ArgumentParser(description='Turn English text into speech with Kokoro.')
    parser.add_argument('text')
    parser.add_argument('--voice', default='af_heart', choices=VOICES, metavar='VOICE')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--output', default='output.wav')
    args = parser.parse_args()

    audio, sample_rate = Kokoro().generate_audio(args.text, args.voice, args.speed)
    sf.write(args.output, audio, sample_rate)
    print(f'Audio saved to {args.output}')


if __name__ == '__main__':
    main()
