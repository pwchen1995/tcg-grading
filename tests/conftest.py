import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]


import hashlib

import pytest

DATA = Path(__file__).parent.parent / "tcg_grader" / "data"


@pytest.fixture(scope="session", autouse=True)
def shipped_data_untouched():
    """測試不可以改到出貨的背面模型（tcg_grader/data）：跑完以後內容要和跑之前一模一樣。"""
    digest = lambda: {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted(DATA.glob("*.npz"))}
    before = digest()
    yield
    assert digest() == before, "測試改到了 tcg_grader/data 裡的背面模型"
