"""Fixtures for the RAG tests. Everything here runs offline: hash embeddings and the mock LLM."""
import json
import sys
from pathlib import Path

import pytest
from PIL import ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core.config import Settings  # noqa: E402


def _dejavu_or_arial():
    """The OCR tests draw text with DejaVuSans.ttf, which Windows does not ship. Use Arial there."""
    original = ImageFont.truetype
    try:
        original("DejaVuSans.ttf", 10)
    except OSError:
        def truetype(font=None, *args, **kw):
            return original("arial.ttf" if font == "DejaVuSans.ttf" else font, *args, **kw)

        ImageFont.truetype = truetype


_dejavu_or_arial()


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "runtime", embedding_backend="hash", llm_provider="mock",
                    min_dense_score=0.05)


@pytest.fixture
def spy():
    from core.llm_providers import MockLLMProvider

    return MockLLMProvider()


@pytest.fixture
def service(settings, spy):
    from rag_engine.service import RagService

    return RagService(settings, provider=spy)


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    from generate_sample_data import generate

    out = tmp_path_factory.mktemp("samples")
    generate(out)
    return out


@pytest.fixture(scope="session")
def benchmark(sample_dir):
    return json.loads((sample_dir / "rag_eval_benchmark.json").read_text(encoding="utf-8"))
