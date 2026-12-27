import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import gradio as gr
import numpy as np

from models import VOICES, Kokoro

MAX_CHARS = 1000
# A folder that outlives restarts, like a mounted bucket. Each day gets a folder, and each speech adds a line to its
# usage file, with the text unless it is an example. Without it nothing is kept and the info box does not mention it
USAGE = os.environ.get('KOKORO_USAGE')
USAGE_LOCK = Lock()
TEXT_NOTE = 'Text you send may be kept for a while to check the results, then deleted. Examples are not saved.'
GROUPS = {'af': 'US, female', 'am': 'US, male', 'bf': 'UK, female', 'bm': 'UK, male'}
VOICE_NAMES = {v: f'{v[3:].title()} ({GROUPS[v[:2]]})' for v in VOICES}
# The GitHub mark from Octicons
GITHUB_ICON = """<svg viewBox="0 0 16 16" aria-hidden="true">
<path fill="currentColor" d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0
1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95
0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2
.27-1.53-1.03-2.2-.82 -2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64
3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55 -2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82
1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8
8-8Z"/></svg>"""
# The filled star from Octicons
STAR = """
<a href="https://github.com/yakhyo/kokoro-onnx" target="_blank" rel="noopener">
<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 .25a.75.75 0 0 1 .673.418l1.882
3.815 4.21.612a.75.75 0 0 1 .416 1.279l-3.046 2.97.719 4.192a.751.751 0 0 1-1.088.791L8 12.347l-3.766 1.98a.75.75 0 0
1-1.088-.79l.72-4.194L.818 6.374a.75.75 0 0 1 .416-1.28l4.21-.611L7.327.668A.75.75 0 0 1 8 .25Z"/></svg>
<span>Star<span> on GitHub</span></span></a>
"""
TITLE = f"""
<h2><a href="https://github.com/yakhyo/kokoro-onnx" target="_blank" rel="noopener">Kokoro TTS</a></h2>
<div class="repo"><a href="https://github.com/yakhyo/kokoro-onnx" target="_blank" rel="noopener">
{GITHUB_ICON}github.com/yakhyo/kokoro-onnx</a></div>
"""
ABOUT = f"""
<button type="button" aria-label="About this demo">i</button>
<div><section>
<strong>About this demo</strong>
<p>Type English text, pick a voice, and listen. Kokoro-82M v1.0 runs with ONNX Runtime.</p>
{f'<p>{TEXT_NOTE}</p>' if USAGE else ''}
<p><a href="https://huggingface.co/hexgrad/Kokoro-82M" target="_blank" rel="noopener">Model</a> ·
<a href="https://github.com/yakhyo/kokoro-onnx" target="_blank" rel="noopener">Code</a></p>
</section></div>
"""
# The header is the one of the UniFace demo. Gradio has no switch, so the Dark checkbox is drawn as one
THEME = gr.themes.Default().set(block_info_text_color='*neutral_600')
CSS = """
#top { align-items: center }
#dark .block { padding: 4px 0; border: 0; background: none }
#title .html-container, #about .html-container { padding: 0; overflow: visible }
#title h2 { margin: 0; font-size: var(--text-xl); font-weight: 600; line-height: 1.3 }
#title a { color: inherit; text-decoration: none }
#title a:hover { text-decoration: underline }
#title .repo { display: flex; flex-wrap: wrap; gap: 2px 12px; margin-top: 2px; font-size: var(--text-sm);
    line-height: 20px; color: var(--block-info-text-color) }
#title .repo a { display: inline-flex; align-items: flex-start; gap: 6px }
#title .repo svg { flex: none; margin-top: 3px }  /* in the middle of the first line */
#title svg { width: 14px; height: 14px }
#about { position: relative; flex: none; width: auto; min-width: 0 !important; overflow: visible !important }
#about button { display: block; position: relative; width: 18px; height: 18px; border: 1px solid currentColor;
    border-radius: 50%; font-size: 11px; line-height: 1; color: var(--block-info-text-color) }
#about button::after { content: ''; position: absolute; inset: -8px }  /* easier to tap */
#about button + div { display: none; position: absolute; z-index: 100; top: 100%; right: 0; padding-top: 8px }
#about:is(:hover, :focus-within) button + div { display: block }
#about section { width: min(290px, 80vw); padding: 12px 14px; border: 1px solid var(--border-color-primary);
    border-radius: 8px; background: var(--background-fill-primary); box-shadow: var(--shadow-drop-lg);
    font-size: var(--text-sm) }
#about p { margin: 8px 0 0 }
#about a { color: var(--link-text-color); text-decoration: underline }
#star { flex: none; width: auto; min-width: 0 !important }
#star .html-container { padding: 0 }
#star a { display: flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 6px;
    font-size: var(--text-sm); border: 1px solid var(--border-color-primary); color: inherit; text-decoration: none }
#star a:hover { border-color: var(--color-accent) }
#star svg { width: 14px; height: 14px; color: var(--color-accent) }
#dark span { position: absolute; clip-path: inset(50%) }
#dark input { width: 40px; height: 22px; padding: 1px; border: 1px solid #a1a1aa80; border-radius: 11px;
    background: #a1a1aa30 }
#dark input::before { content: ''; display: block; width: 18px; height: 18px; border-radius: 50%;
    background: white url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2352525b' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M6.3 17.7l-1.4 1.4M19.1 4.9l-1.4 1.4'/%3E%3C/svg%3E") center / 11px no-repeat }
#dark input:checked::before { margin-left: 18px; background-color: black; background-size: 10px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white' stroke='white' stroke-width='2' stroke-linejoin='round'%3E%3Cpath d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/%3E%3C/svg%3E") }
html:has(body.dark) { color-scheme: dark }
#counter { margin: -20px 0 -14px; text-align: right; font-size: var(--text-sm); color: var(--body-text-color-subdued) }
#speech { min-height: 184px }
#examples :is(th, td) { padding: 10px 12px; text-align: left; vertical-align: top }
@media (min-width: 640px) { #examples td:last-child { white-space: nowrap } }
@media (max-width: 800px) {
    #top { position: relative; align-items: flex-start }
    #about { margin-top: 6px }
    #title .repo { margin-top: 10px }  /* room for the star button, which is on the right of this line */
    #star { position: absolute; right: 0; bottom: -3px }
}
@media (max-width: 374px) { #star span span { display: none } }
"""
# Room for the Hugging Face badge. It is here because Gradio changes rules for body inside @media in CSS
HEAD = """
<style>
@media (min-width: 801px) { body:has(#huggingface-space-header) #about { margin-right: 256px !important } }
@media (max-width: 800px) { body:has(#huggingface-space-header) #top { margin-top: 48px } }
</style>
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

SAMPLE_TEXTS = {example for example, _ in EXAMPLES}  # the text in the box when the page opens is one of them

kokoro = Kokoro()


def count(request, text, voice, speed, audio_format):
    """Add a line about one speech to today's usage file."""
    if not USAGE:
        return
    now = datetime.now(timezone.utc)
    example = text in SAMPLE_TEXTS
    line = {
        'time': now.isoformat(timespec='seconds'),
        # app is this page, api is gradio_client or another client, mcp is an MCP client
        'source': request.headers.get('x-gradio-user', 'other'),
        'voice': voice,
        'speed': speed,
        'format': audio_format,
        'chars': len(text),
        'example': example,
    }
    if not example:
        line['text'] = text
    try:
        folder = Path(USAGE, str(now.date()))
        folder.mkdir(parents=True, exist_ok=True)
        with USAGE_LOCK, open(folder / 'usage.jsonl', 'a') as file:
            file.write(json.dumps(line, ensure_ascii=False) + '\n')
    except OSError as e:  # the speech is still returned
        print(f'Usage not saved: {e}')


def speak(text, voice, speed, audio_format, request: gr.Request):
    if len(text) > MAX_CHARS:
        raise gr.Error(f'The text is too long. The limit is {MAX_CHARS} characters.')
    try:
        audio, sample_rate = kokoro.generate_audio(text, voice, speed)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    count(request, text, voice, speed, audio_format)
    return gr.Audio((sample_rate, (audio.clip(-1, 1) * 32767).astype(np.int16)), format=audio_format)


with gr.Blocks(title='Kokoro TTS', delete_cache=(3600, 3600)) as demo:
    with gr.Row(elem_id='top'):
        gr.HTML(TITLE, elem_id='title', apply_default_css=False)
        gr.HTML(STAR, elem_id='star', apply_default_css=False)
        with gr.Column(scale=0, min_width=40, elem_id='dark'):
            dark = gr.Checkbox(label='Dark', container=False)
        gr.HTML(ABOUT, elem_id='about', apply_default_css=False)
        dark.input(None, dark, js="(on) => { document.body.classList.toggle('dark', on) }")
        demo.load(None, None, dark, js="() => document.body.classList.contains('dark')")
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
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=[])
