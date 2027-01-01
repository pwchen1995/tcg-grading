"""讓手機自己找到這台 Mac（第 21 輪）：伺服器開著的時候，用 Bonjour 在家裡的網路上說「我在這裡」。

直接用系統的 dns_sd（libSystem），不另外開程式：登記跟著這個程序，不管怎麼結束（kill -9 也一樣）系統都會收掉。
手機看 TXT 紀錄組位址：host = 這台 Mac 的 .local 名字（不是 IP，路由器換位址也不變）、port = 埠、id = 這台 Mac 的編號（認得是不是同一台）。
"""
import ctypes
import select
import threading
import time
import uuid

from . import store
from .runlog import log

KIND = b"_tcggrader._tcp"
NAME = "TCG Grader"
EVERY = 30                                              # 幾秒看一次 Mac 有沒有改名；沒有登記成的話也是隔這麼久再試
_REPLY = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p)


def mac_id():
    """這台 Mac 的編號：第一次隨便取一個，存在 cards.json 旁邊，之後都用它。"""
    f = store.ROOT.parent / "mac_id"
    got = f.read_text().strip() if f.exists() else ""
    if not got:
        got = uuid.uuid4().hex
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(".mac_id.tmp")
        tmp.write_text(got + "\n")
        tmp.replace(f)
    return got


def txt(host, port, mid):
    """TXT 紀錄：每一項前面一個位元組的長度。拿不到 Mac 的名字就不寫 host（手機改用查到的 IPv4）。"""
    items = (["host=%s.local" % host] if host else []) + ["port=%d" % port, "id=" + mid]
    return b"".join(bytes([len(b)]) + b for b in (i.encode() for i in items))


def advertise(port, phone_port, host, test=None):
    """在背景登記，馬上返回。只有手機用的那個埠才登記：別的埠是測試、第二個伺服器，不能讓手機找到。
    host：現在這台 Mac 叫什麼（每次當場問）。test：測試用的服務名稱，給了就不管是哪個埠。"""
    if port != phone_port and not test:
        return
    threading.Thread(target=_keep, args=(port, test or NAME, host), daemon=True).start()


def _keep(port, name, host):
    """一直登記著：Mac 改名、系統的 Bonjour 重開過就重新登記。沒有成功只寫一行（同一個原因不重複寫），伺服器照開。"""
    said = None
    while True:
        try:
            why = _hold(port, name, host)
        except Exception as e:
            why = type(e).__name__
        if why and why != said:
            log.warning("Bonjour 沒有登記成（%s）：手機不會自己找到這台 Mac，用位址照樣連得到", why)
        said = why
        if why:
            time.sleep(EVERY)


def _hold(port, name, host):
    """登記一次，等到要重來才返回：None = Mac 改名了；其他 = 沒有登記成的原因。"""
    lib = ctypes.CDLL(None)
    now, ref, answer = host(), ctypes.c_void_p(), []
    record = txt(now, port, mac_id())
    reply = _REPLY(lambda _ref, _flags, error, *_: answer.append(error))
    error = lib.DNSServiceRegister(ctypes.byref(ref), ctypes.c_uint32(0), ctypes.c_uint32(0), name.encode(), KIND, None, None,
                                   ctypes.c_uint16(((port & 255) << 8) | port >> 8), ctypes.c_uint16(len(record)), record, reply, None)   # 埠要網路的位元組順序
    if error:
        return error
    try:
        fd = lib.DNSServiceRefSockFD(ref)
        while True:
            if select.select([fd], [], [], EVERY)[0]:
                error = lib.DNSServiceProcessResult(ref) or answer and answer[-1]
                if error:                               # 系統的 Bonjour 停了，或不准登記（區域網路的權限）
                    return error
            elif (host() or now) != now:
                return None
    finally:
        lib.DNSServiceRefDeallocate(ref)
