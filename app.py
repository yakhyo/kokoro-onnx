import gradio as gr
import numpy as np

from models import VOICES, Kokoro

MAX_CHARS = 1000
GROUPS = {'af': 'US, female', 'am': 'US, male', 'bf': 'UK, female', 'bm': 'UK, male'}
VOICE_NAMES = {v: f'{v[3:].title()} ({GROUPS[v[:2]]})' for v in VOICES}
CSS = """
#counter { margin: -20px 0 -14px; text-align: right; font-size: var(--text-sm); color: var(--body-text-color-subdued) }
#speech { min-height: 184px }
#examples :is(th, td) { padding: 10px 12px; text-align: left; vertical-align: top }
@media (min-width: 640px) { #examples td:last-child { white-space: nowrap } }
"""
HONEY = (
    'Did you know that honey never spoils? Archaeologists have found pots of honey in ancient Egyptian tombs '
    'that are over 3,000 years old and still edible!'
)
LEARNING = (
    'Machine learning models rely on large datasets and complex algorithms to identify patterns and make predictions.'
)
EXAMPLES = [
    [HONEY, 'af_heart'],
    ['The train to Bath leaves at 9:45, and a ticket costs £12.50.', 'bf_emma'],
    [LEARNING, 'am_michael'],
]

kokoro = Kokoro()


def speak(text, voice, speed, audio_format):
    if len(text) > MAX_CHARS:
        raise gr.Error(f'The text is too long. The limit is {MAX_CHARS} characters.')
    try:
        audio, sample_rate = kokoro.generate_audio(text, voice, speed)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    return gr.Audio((sample_rate, (audio.clip(-1, 1) * 32767).astype(np.int16)), format=audio_format)


with gr.Blocks(title='Kokoro TTS', delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        '## Kokoro TTS\nType English text, pick a voice, and listen. [GitHub](https://github.com/yakhyo/kokoro-onnx)'
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(HONEY, label='Text', lines=6, max_length=MAX_CHARS)
            counter = gr.HTML(f'{len(HONEY)} / {MAX_CHARS}', elem_id='counter', padding=False)
            voice = gr.Dropdown(
                [(name, v) for v, name in VOICE_NAMES.items()],
                label='Voice',
                info='American voices first, then British. The best ones are at the top of each group.',
                filterable=False,
            )
            with gr.Row():
                speed = gr.Slider(0.5, 2, value=1, step=0.1, label='Speed', scale=2)
                audio_format = gr.Radio(['wav', 'mp3'], value='wav', label='Format', min_width=160)
            button = gr.Button('Generate speech', variant='primary')
        with gr.Column():
            output = gr.Audio(label='Speech', autoplay=True, interactive=False, buttons=['download'], elem_id='speech')
            # HTML cells show the whole text. gr.Examples cuts it after 60 characters.
            examples = gr.Dataset(
                components=['html', 'html'],
                samples=[[example, VOICE_NAMES[name]] for example, name in EXAMPLES],
                headers=['Text', 'Voice'],
                label='Click an example to hear it',
                type='index',
                elem_id='examples',
            )

    inputs = [text, voice, speed, audio_format]
    gr.on([button.click, text.submit], speak, inputs, output, api_name='speak')
    text.change(None, text, counter, js=f'text => `${{text.length}} / {MAX_CHARS}`')
    examples.click(
        lambda i: EXAMPLES[i], examples, [text, voice], show_progress='hidden', api_visibility='private'
    ).then(speak, inputs, output, api_visibility='private')

if __name__ == '__main__':
    demo.launch(css=CSS, footer_links=[])
