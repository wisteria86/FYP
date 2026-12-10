"""Download every model Hikari needs before first start, so the first call does not wait on downloads.

Safe to run again: anything already downloaded is kept. Run from the VoiceBot folder:
    .venv\\Scripts\\python.exe scripts\\setup_models.py
"""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
except ImportError:
    pass


def speech_recognition():
    # Nemotron streaming recognition (the default English recognizer).
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'setup_nemotron.py')], check=True)


def voices():
    # Piper is the default English voice; Kitten is the lighter alternative in Settings.
    from modules.tts_english import ensure_model
    for engine in ('piper', 'kitten'):
        print(f'{engine} voice ready:', ensure_model(engine), flush=True)


def document_search():
    # MiniLM turns uploaded company documents into searchable vectors. Loading it through the app's own
    # adapter downloads it to the same place the app looks, and works without Windows symlink rights.
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    from integrations.embeddings import embedding_provider
    size = len(embedding_provider().generate_embedding(['Hikari setup check'])[0])
    print(f'Document search model ready ({size}-dimension vectors).', flush=True)


STEPS = [('Speech recognition (Nemotron)', speech_recognition),
         ('Voices (Piper, Kitten)', voices),
         ('Document search (MiniLM)', document_search)]


def main():
    failed = []
    for title, step in STEPS:
        print(f'\n-- {title}', flush=True)
        try:
            step()
        except Exception as exc:  # Keep going: one failed download should not hide the others.
            print(f'   FAILED: {exc}', flush=True)
            failed.append(title)
    if failed:
        print('\nThese downloads failed and will be retried the next time you run setup:', ', '.join(failed))
        return 1
    print('\nAll models are ready.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
