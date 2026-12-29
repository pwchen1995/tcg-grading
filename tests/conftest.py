import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]


import hashlib
import json
import shutil

import pytest

DATA = Path(__file__).parent.parent / "tcg_grader" / "data"


@pytest.fixture(scope="session", autouse=True)
def shipped_data_untouched():
    """測試不可以改到出貨的背面模型（tcg_grader/data）：跑完以後內容要和跑之前一模一樣。"""
    digest = lambda: {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted(DATA.glob("*.npz"))}
    before = digest()
    yield
    assert digest() == before, "測試改到了 tcg_grader/data 裡的背面模型"


@pytest.fixture(scope="session", autouse=True)
def own_log_and_lock(tmp_path_factory):
    """測試不寫正在跑的伺服器的紀錄檔，也不拿它的計算鎖（不然測試和卡主的掃描會互相等）。"""
    from tcg_grader import compute_lock, runlog
    was = runlog.FOLDER, compute_lock.FILE
    runlog.FOLDER = tmp_path_factory.mktemp("log")
    compute_lock.FILE = tmp_path_factory.mktemp("lock") / "compute.lock"
    yield
    runlog.FOLDER, compute_lock.FILE = was


@pytest.fixture(scope="session", autouse=True)
def owner_refs_untouched(tmp_path_factory):
    """測試只用 refs/ 的一份複本：reference._index 碰到存錯的筆會改檔、刪圖（第 14b 輪），真的 refs/ 是正在跑的伺服器也在用的。
    跑完以後，跑之前就有的圖和 index 裡的筆都要還在（多出來的不管：卡主這時候可能正在掃新的卡）。"""
    from tcg_grader import reference
    real, copy = reference.REFS, tmp_path_factory.mktemp("refs_copy") / "refs"

    def entries():
        f = real / "index.json"
        return json.loads(f.read_text()) if f.exists() else {}
    before, pictures = entries(), {f.name for f in real.glob("*.*g")} if real.exists() else set()
    if real.exists():
        shutil.copytree(real, copy)
    reference.REFS = copy
    yield
    reference.REFS = real
    now = entries()
    assert all(now.get(k, {}).get("id") == e.get("id") for k, e in before.items()) and all((real / n).exists() for n in pictures), "測試改到了真的 refs/"
