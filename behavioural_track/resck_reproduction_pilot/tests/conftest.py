import pytest


@pytest.fixture(scope="session")
def tok():
    """Gemma 3 tokenizer from the local HF cache (1B and 4B share it: identical tokenizer.json)."""
    try:
        from transformers import AutoTokenizer

        try:
            return AutoTokenizer.from_pretrained("google/gemma-3-4b-it", local_files_only=True)
        except OSError:  # not cached (e.g. Kaggle): download, needs HF_TOKEN for the gated repo
            return AutoTokenizer.from_pretrained("google/gemma-3-4b-it")
    except Exception as e:  # no network / no token / no transformers
        pytest.skip(f"Gemma tokenizer not available offline: {e}")
