import shutil

import pytest

from dvx.models import load_model
from dvx.record import engine_source

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TINY_REV = "9fb191250dd56d0ba7ec9785a025ed29c03d5998"

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
needs_checkout = pytest.mark.skipif(
    engine_source()["commit"] is None, reason="needs git and a git checkout of dvx"
)


@pytest.fixture
def tiny():
    return load_model(TINY, TINY_REV, "cpu")
