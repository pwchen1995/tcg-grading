"""Apple Vision（只在 macOS 有）。只用來找卡片的大概位置，不進量測。

- 矩形偵測（VNDetectRectanglesRequest）：回傳四邊形，卡片外緣和印刷框都可能出現。
- 前景遮罩（VNGenerateForegroundInstanceMaskRequest）：把「主體」和背景分開，得到卡片的輪廓。
  淺色桌面、陰影、有洞的背景都分得開。

沒有 Vision（不是 macOS、沒裝 pyobjc-framework-Vision、或系統太舊）時 detect() 回傳空的結果。
"""
import cv2
import numpy as np

MAX_SIDE = 2000  # 送給 Vision 的縮圖長邊（px）。Vision 只給粗定位，後面會在原圖上重新擬合
PAD = 0.2        # detect(pad=PAD)：四周先補 20% 的邊（複製最外圈像素）。卡片幾乎佔滿畫面時，不補邊的前景遮罩
                 # 常常只抓到印刷框以內：合成照片（卡片離畫面邊緣 0.5–3 mm，48 張）不補邊 26 張抓錯，補 20% 剩 3 張。
                 # 反過來，卡片和背景顏色接近時不補邊的比較準，所以 card.py 兩種都跑


def _cgimage(u8):
    import Quartz
    h, w = u8.shape[:2]
    data = np.dstack([u8, np.full((h, w), 255, np.uint8)]).tobytes()
    # CFData：影像放掉時像素跟著放掉。CGDataProviderCreateWithData 沒有給放掉的函式，每一次都留下一份（1200 × 1600 是 7.5 MB），程式關掉才還
    provider = Quartz.CGDataProviderCreateWithCFData(Quartz.CFDataCreate(None, data, len(data)))
    img = Quartz.CGImageCreate(w, h, 8, 32, w * 4, Quartz.CGColorSpaceCreateDeviceRGB(),
                               Quartz.kCGImageAlphaNoneSkipLast, provider, None, False,
                               Quartz.kCGRenderingIntentDefault)
    return img, data  # data 要活到 Vision 跑完


def _rectangles(handler, w, h):
    import Vision
    req = Vision.VNDetectRectanglesRequest.alloc().init()
    req.setMaximumObservations_(16)
    req.setMinimumAspectRatio_(0.5)
    req.setMaximumAspectRatio_(1.0)
    req.setMinimumSize_(0.2)
    req.setQuadratureTolerance_(30.0)
    req.setMinimumConfidence_(0.0)
    ok, _ = handler.performRequests_error_([req], None)
    if not ok:
        return []
    return [np.array([[p.x * w, (1.0 - p.y) * h] for p in
                      (o.topLeft(), o.topRight(), o.bottomRight(), o.bottomLeft())])
            for o in req.results() or []]


def _mask(handler):
    """前景遮罩（float32，0–1，和縮圖一樣大）。沒有主體或系統不支援時回傳 None。"""
    import Quartz
    import Vision
    import objc
    if not hasattr(Vision, "VNGenerateForegroundInstanceMaskRequest"):
        return None
    # 這個方法給的遮罩要由呼叫的人放掉（標頭寫 CF_RETURNS_RETAINED），pyobjc 12.0 沒有記這一點：每次留下一張遮罩（1200 × 1600 是 7.3 MB）。補上以後會自己放
    objc.registerMetaDataForSelector(b"VNInstanceMaskObservation", b"generateScaledMaskForImageForInstances:fromRequestHandler:error:",
                                     {"retval": {"already_cfretained": True}, "arguments": {4: {"type_modifier": b"o"}}})
    req = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    ok, _ = handler.performRequests_error_([req], None)
    res = req.results() if ok else None
    if not res:
        return None
    pb, _ = res[0].generateScaledMaskForImageForInstances_fromRequestHandler_error_(
        res[0].allInstances(), handler, None)
    if pb is None:
        return None
    Quartz.CVPixelBufferLockBaseAddress(pb, 0)
    try:
        w, h = Quartz.CVPixelBufferGetWidth(pb), Quartz.CVPixelBufferGetHeight(pb)
        bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
        buf = Quartz.CVPixelBufferGetBaseAddress(pb).as_buffer(bpr * h)
        return np.frombuffer(buf, np.float32).reshape(h, bpr // 4)[:, :w].copy()
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(pb, 0)


def detect(rgb, pad=0.0):
    """回傳 {"rects": [4 個角 px（原圖座標，順序不保證）, ...], "mask": 前景遮罩或 None, "scale": 遮罩 ÷ 原圖,
    "offset": 遮罩左上角在原圖的位置 px（補了邊就是負的）}。pad = 四周補多少邊（長邊的比例）。

    rgb 是 float 0–1。Vision 不能用時回傳 {"rects": [], "mask": None, "scale": 1.0, "offset": 0.0}。
    遮罩像素 (i, j) 對應原圖的 (i / scale + offset, j / scale + offset)。
    """
    none = {"rects": [], "mask": None, "scale": 1.0, "offset": 0.0}
    try:
        import objc
        import Vision
    except ImportError:
        return none
    h, w = rgb.shape[:2]
    pad = int(pad * max(h, w))
    s = min(1.0, MAX_SIDE / (max(h, w) + 2 * pad))
    small = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    p = int(round(pad * s))
    small = cv2.copyMakeBorder(small, p, p, p, p, cv2.BORDER_REPLICATE)
    u8 = np.ascontiguousarray((np.clip(small, 0, 1) * 255 + 0.5).astype(np.uint8))
    try:
        with objc.autorelease_pool():
            img, data = _cgimage(u8)
            handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None)
            ph, pw = u8.shape[:2]
            rects = [r / s - p / s for r in _rectangles(handler, pw, ph)]
            out = {"rects": rects, "mask": _mask(handler), "scale": s, "offset": -p / s}
            del handler, img, data          # 在 pool 裡放掉：出了 pool 才放，它們留下的東西要等外面的 pool（一直開著的程式沒有）
        return out
    except Exception:  # Vision 在這台機器上跑不起來：當成沒有 Vision
        return none
