"""手機伺服器（phone_server）和評分服務（grade_service）共用的鎖：兩個程式不同時算（一起算會把記憶體吃光）。

只有這兩個程式用這個檔案；和 out/build/heavy.lock 是兩回事（那一個開發的長工作會拿好幾分鐘，手機的掃描不等它）。
手機伺服器會等；評分服務拿不到就回「忙」、從不等，所以不會互相卡死，手機的掃描最多等評分服務手上的那一件。程式死掉時系統會自己放開。
"""
import fcntl
import os
import threading
import time
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "out" / "compute.lock"


class ComputeLock:
    """用法和 threading.Lock 一樣（acquire(timeout)、release()、with）：先拿這個程式自己的，再拿兩個程式共用的。"""

    def __init__(self):
        self._mine, self._fd = threading.Lock(), None

    def acquire(self, timeout=-1):
        """timeout = -1 一直等，0 不等。回傳有沒有拿到。"""
        end = time.monotonic() + timeout
        if not self._mine.acquire(timeout=timeout):
            return False
        fd = None
        try:
            FILE.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(FILE, os.O_RDWR | os.O_CREAT, 0o644)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | (0 if timeout < 0 else fcntl.LOCK_NB))
                    self._fd = fd
                    return True
                except BlockingIOError:
                    if time.monotonic() >= end:
                        break
                    time.sleep(0.01)              # 評分服務一件接一件時，中間只空幾毫秒：看得太疏會一直錯過
        except BaseException:
            self._drop(fd)
            raise
        self._drop(fd)
        return False

    def _drop(self, fd):
        if fd is not None:
            os.close(fd)                                # 關掉就放開
        self._mine.release()

    def release(self):
        fd, self._fd = self._fd, None
        self._drop(fd)

    def __enter__(self):
        self.acquire()

    def __exit__(self, *exc):
        self.release()
