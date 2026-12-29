"""伺服器的紀錄檔：out/<名字>.log（一個約 1 MB，最多留 3 個），和 out/<名字>.crash.log（Python 自己死掉時 faulthandler 寫的）。

各模組用 log 寫；只有 start() 才開檔案，測試和命令列工具不寫。不寫連線的位址，也不寫照片的內容。
"""
import copy
import faulthandler
import logging
import sys
import time
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "out"
MAX_BYTES = 2**20

log = logging.getLogger("tcg_grader")
log.addHandler(logging.NullHandler())                   # 沒有 start()：什麼都不印


class _NoMessage(logging.Formatter):
    """例外只寫種類和在哪一行，不寫訊息（評分服務：訊息裡可能有請求的內容）。"""

    def format(self, record):
        record = copy.copy(record)
        record.exc_text = None                          # 別的 handler 先排好、含訊息的那一份不用
        return super().format(record)

    def formatException(self, info):
        return "".join(traceback.format_tb(info[2])) + info[0].__name__


def start(name, messages=True):
    """開始寫紀錄檔。messages = False：例外的訊息不寫。開不了檔案（磁碟滿了）只講一聲，伺服器照開。"""
    try:
        _start(name, messages)
    except OSError as e:
        print("紀錄檔開不了（%s）：這一次沒有紀錄" % type(e).__name__, file=sys.stderr, flush=True)


def _start(name, messages):
    FOLDER.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(FOLDER / (name + ".log"), maxBytes=MAX_BYTES, backupCount=2, encoding="utf-8")
    h.setFormatter((logging.Formatter if messages else _NoMessage)("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    f = FOLDER / (name + ".crash.log")
    crash = open(f, "w" if f.exists() and f.stat().st_size > MAX_BYTES else "a")
    crash.write(time.strftime("%Y-%m-%d %H:%M:%S start\n"))
    crash.flush()
    faulthandler.enable(crash)                          # 檔案留著不關：死掉的那一刻才寫
