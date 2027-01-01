"""第 14 輪：沒有（完整）印刷框的卡怎麼量置中。每個方向（左右 lr、上下 tb）自己走一條梯子，用第一個成立的：

  frame          整條印刷框（centering.measure，和以前一樣）                         算進 PSA 上限（正面：看下面 G-1）
  partial        照片裡相對的兩邊各有一段印刷框（centering.partial_axis）             正面：官方圖說這個方向是對的才算（G-1）
  picture_frame  和官方圖比，官方圖自己在這個方向有框                                 算進 PSA 上限
  picture        和官方圖比，官方圖自己也沒有框（不知道圖裁在哪裡）                     只給人看
  soft           背面的漸層邊框（centering.soft_back）                             算進 PSA 上限
  None           都沒有：講原因

一條規則：零點是在影像上量到的（照片裡的框，或這個版本的官方圖裡的框），而且外緣檢查過了，才算進上限（use = "cap"）；
其他的只給人看（"show"），或沒有讀數（"none"）。「只給人看」的讀數不改分數，也不讓「置中還沒有確定」那一句消失。
第 14b 輪 G-1：正面沒有整圈的印刷框（_whole_frame）時，照片裡找到的線可能是圖案的一部分：官方圖比出來一樣才算，沒有圖可以核對的只給人看（why = "unchecked"）。

官方圖的比法（out/build/r14-frameless/proto-picture 的 near8_lin）：靠邊 8 mm 內的印刷小塊，照片裡離切邊多遠 − 官方圖裡離圖邊多遠。
全部是固定公式，單位 mm；卡片座標左上角 (0, 0)、右下角 (63, 88)。
"""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from . import card, centering, quality, reference
from .card import CARD_H_MM, CARD_W_MM, SIDES
from .centering import AXES

P = reference.WORK_PPM

# ---------------------------------------------------------------- 每個方向的記錄

BORDER_MM = {"pokemon-en": 2.5, "pokemon-ja": 2.5, "onepiece": 2.77}   # 沒有框時換算佔比用的邊框寬（有框的寶可夢左＋右 4.6–5.3 mm 的一半；
                                                                       # 海賊王 OP13-012 一般版的官方圖 5.54 mm 的一半）。別種卡只給 mm
SIGMA_MM = {"picture_frame": {"lr": 0.04, "tb": 0.06},                 # 官方圖有框：只剩比對和外緣的誤差
            "picture": {"lr": 0.16, "tb": 0.19}}                       # 官方圖沒有框：加上圖自己裁偏多少（六張有框的圖散布 0.14，最大一張 0.31）
PICTURE_WORST_MM = 0.3  # 給人看的「官方圖本身最多可能差多少」（同上：六張裡最大的 0.31）。官方圖自己的框偏得比這多就不當成框，只是圖案裡的線：
                        # 八十五張公開的圖，看起來對的框最多偏 0.305，圖案裡的線從 0.518 起（1.06、1.64、1.68）
WHOLE_DIFF_MM = 0.9     # 四邊都「找到」線，也可能有一邊停在圖案裡的線上（第 14b 輪 G-1）。公開的圖檔直接量、再畫成斜的、糊的照片量（一百五十六個檔、四種拍法）：
                        # 真的整圈框左＋右和上＋下最多差 0.73 mm（卡主的正面最多 0.43；把框塗掉一部分還讀得對的 0.78）。假的從 0.99 起：
                        # 1.07、1.38，Mewtwo V 072/078 的下邊停在版權小字上（2.54、2.57、1.05、2.51 mm，讀成 71/29，真的 50）1.45–1.69，兩張日文卡 2.26 以上。
                        # 也有假的差不到 0.9（OP06-118 的圖案，0.53；那一次的誤差有 ±15），四條線的寬度分不出來：README 有寫
UNEVEN_MM = 7.0         # 第 15 輪 E：左＋右的邊框加起來比這寬：這種卡的邊框本來就不是一樣寬（e-Card：左邊多一條點狀碼），量到的左右、上下都不是置中。
                        # 卡裁歪只會移動框，不會改變左＋右。公開的圖檔直接量：真的整圈框 139 個檔最寬 6.04 mm（第二名 5.39），37 張 e-Card 裡量得到這條寬邊的 35 張最窄 8.10 mm
DOTS = ((17, 0.235, 0.10), (101, 0.38, 0.15))   # 第 20 輪 Q-044：框線沿著邊是連續的；每隔固定距離多一點或斷一下的，是一排點，不是框（_dots）。(拿掉多長的慢變化（格，0.05 mm）, 多強算一排點, 照片糊、線又淡的時候多強就算)：
                        # 0.85 mm 看點：公開的圖檔直接量（四種裁切）和畫成照片，算進分數的框線 1828 條最高 0.202（卡主的掃描 54 條最高 0.086）；e-Card 畫成照片 518 張，
                        # 停在點狀條上、以前算進分數的 10 張最低 0.326（本來就不算的 0.274）
                        # 5 mm 看長一點的虛線：同一批框線最高 0.344；畫的虛線（每 0.8–5 mm 一段、實線七成以下）只靠這個抓的最低 0.411。取中間
PALE_DE = 15.0          # 照片糊到 quality.LOW_EDGE_WIDTH_MM 以上時點會糊成一條淡的線，忽強忽弱也跟著變小：裡外色差比這小的線用 DOTS 比較低的那個界。
                        # 停在點狀條上的線色差 5.7–12.2（40 條）。外緣糊 0.20–0.32 mm 的合成照片：真的淡的框算進分數的 64 條最高 0.063、0.104（一條都不會少）；
                        # e-Card 1332 張裡以前算進分數的 14 張每一張都有一條線超過（只用清楚照片的界會漏 8 張）。比 0.30 mm 糊的整面本來就不量（quality）
SIDE_FAIL_MM = 0.25     # 一邊的外緣不可靠：這個方向的標準差至少 0.25 mm（005f 下邊：兩個可能的切邊差 0.23 mm）
SCALE_XY = 0.007        # 對不上就不拿官方圖給讀數（第 14 輪修復：圖只裁掉一邊 0.9 mm 差 0.015）。外緣對的時候，印刷和官方圖的左右、上下比例最多差 0.0046；外緣錯的 0.010 以上
SCALE = (0.98, 1.02)    # 比例：外緣對的 0.992–1.013；圖被裁過 0.935–0.960；外緣抓錯（2bb3）1.06–1.09
LIMITS = {"55": 5.0, "60": 10.0}                                       # 正面 PSA 10 約 55/45、PSA 9 約 60/40：離 50 多少個百分點

NO_WHY = {"outline": "卡片的外緣不可靠（照片翻過來再找一次，位置差太多），這一次不給正面的置中；可以再掃一次",
          "no_picture": "找不到印刷框，也沒有這張卡能用的官方圖可以比",
          "lookup_failed": "找不到印刷框；官方圖這一次沒有拿到，可以再掃一次",
          "no_match": "找不到印刷框；手上的官方圖和這張照片對不上（可能是別的版本）",
          "several": "找不到印刷框；這張卡有好幾個版本的官方圖都對得上，分不出是哪一個版本，所以不拿來比",
          "scale": "官方圖的大小和這張照片對不上（圖被裁過，或卡片的外緣量偏了），這個方向不給讀數；可以再掃一次",
          "cropped": "找不到印刷框；官方圖被裁掉了邊，不能拿來比",
          "few_patches": "找不到印刷框；靠邊的圖案和官方圖對得上的地方太少",
          "no_frame": "找不到印刷框",
          "edge_lost": "這個方向有切邊在照片裡確認不了（被東西蓋住，或和背景、卡套分不開），所以不量；可以再掃一次"}
_WORD = {"lr": "左右", "tb": "上下"}


def record(axis, mm, sigma_mm, border, source, use, why=None, front=True):
    """一個方向的記錄。mm：印刷偏了多少（正 = 往右／往下）；border：一邊的邊框寬（None = 不知道，不換算佔比）。
    {"pct": 左（上）的佔比, "sigma": 佔比的標準差, "mm", "sigma_mm", "border_mm", "source", "use", "why", "limits", "check", "text"}"""
    pct = None if border is None else 50 + 50 * mm / border
    sg = None if border is None else 50 * sigma_mm / border
    r = {"pct": pct, "sigma": sg, "mm": mm, "sigma_mm": sigma_mm, "border_mm": border, "source": source, "use": use, "why": why,
         "limits": None, "check": False}
    return finish(axis, r, front)


def none(axis, why):
    return {"pct": None, "sigma": None, "mm": None, "sigma_mm": None, "border_mm": None, "source": None, "use": "none", "why": why,
            "limits": None, "check": False, "text": "%s：%s" % (_WORD[axis], NO_WHY[why])}


def finish(axis, r, front=True):
    """補上兩條線（只有正面）和給人看的一句話。誤差改過以後（評級盒、幾次合起來）要再叫一次。"""
    if front and r["pct"] is not None:
        off, k = abs(r["pct"] - 50), 2 * r["sigma"]
        r["limits"] = {n: "inside" if off + k <= v else "outside" if off - k > v else "unknown" for n, v in LIMITS.items()}
        r["check"] = r["use"] == "show" and r["limits"]["60"] == "outside" and r["why"] not in ("unchecked", "uneven", "dotted")   # 線可能根本不是框：不拿它叫人當成有風險
    r["text"] = axis_text(axis, r)
    return r


def _share(r):
    return "%.1f/%.1f" % (r["pct"], 100 - r["pct"])


def axis_text(axis, r):
    """一個方向的一句話（README「第 14 輪」有每一種的寫法）。± 是 1 個標準差。"""
    if r["use"] == "none":
        return "%s：%s" % (_WORD[axis], NO_WHY[r["why"]])
    err = "" if r["sigma"] is None else "，誤差約 ±%.*f" % (0 if r["sigma"] >= 2 else 1, r["sigma"])
    if r["source"] == "picture":
        way = ("右" if r["mm"] > 0 else "左") if axis == "lr" else ("下" if r["mm"] > 0 else "上")
        t = "%s：找不到印刷框。和官方圖比，印刷偏%s %.2f mm（%s）。這是本程式的估計，不是 PSA 的量法，不會改變分數；官方圖本身最多可能差 %.1f mm" % (
            _WORD[axis], way, abs(r["mm"]), "誤差約 ±%.2f mm" % r["sigma_mm"] if r["pct"] is None else "大約 %s%s" % (_share(r), err), PICTURE_WORST_MM)
    elif r["source"] == "partial":
        t = "%s：只露出一段印刷框，照那一段量是 %s%s" % (_WORD[axis], _share(r), err)
    elif r["source"] == "picture_frame":
        t = "%s：照片裡看不到印刷框，和有框的官方圖比是 %s%s" % (_WORD[axis], _share(r), err)
    elif r["source"] == "soft":
        t = "%s：邊框是漸層，量顏色變化的中間是 %s%s" % (_WORD[axis], _share(r), err)
    else:
        t = "%s：%s%s" % (_WORD[axis], _share(r), err)
    if r["why"] == "unchecked":                              # 第 14b 輪：不說那是印刷框（可能只是圖案裡的線）
        t = "%s：找到線、量到 %s%s，可是沒有能用的官方圖可以核對那是不是印刷框，只給你看，不會改變分數" % (_WORD[axis], _share(r), err)
    elif r["why"] == "uneven":
        t = "%s：量到 %s%s，可是左右的邊框加起來太寬：這種卡的邊框可能本來就不是四邊一樣寬，或找到的線不是印刷框。這個數字不當成置中，不會改變分數" % (_WORD[axis], _share(r), err)
    elif r["why"] == "dotted":
        t = "%s：量到 %s%s，可是有一邊的線像是一點一點排成的（或照片太糊，分不出來），不能當成印刷框。這個數字不當成置中，不會改變分數" % (_WORD[axis], _share(r), err)
    if r["why"] == "outline_side":
        t += "。這個方向有一邊的外緣不可靠" + ("" if r["source"] == "picture" else "，只給你看，不會改變分數")
    elif r["why"] == "scale":
        t += "。可是官方圖的大小和這張照片對不上（圖被裁過，或卡片的外緣量偏了），只給你看，不會改變分數；可以再掃一次"
    elif r["why"] == "disagree":
        o = r["other"]
        t += "。可是和官方圖比是 %s，兩種量法對不起來，只給你看，不會改變分數" % _share(o)
    if r["check"]:
        t += "。估計偏得比 60/40 多：送評前要把這個方向當成有風險，分數沒有算進去"
    return t


# ---------------------------------------------------------------- 官方圖

GATE_SHARE = 0.40       # 官方圖的小塊有 40% 以上對得上。實測（這裡的程式，377 對）：同一個版本 13 對 0.565 以上，別張 364 對最多 0.215
GATE_INLIERS = 250      # 而且粗對齊的內點到 250。同一個版本 314 以上，別張最多 231（同一張海賊王的一般版對 SP 版，離門檻很近）。
                        # 只分得出「不同的圖」：同一個圖的別的印刷、別的語言過得了（圖對圖 0.65–0.81），所以海賊王的圖只給人看（_front_axis）
GATE_RATIO = 2.0        # 有好幾個版本時，最好的那一個要是第二名的 2 倍
CROP_DE = 10.0          # 圓角外面和邊框的顏色差不到 10 ΔE = 圖的邊被裁掉了（XY04 0–1.2，其他 23–83）
SAMPLE_MM = (35.5, 52.0)   # Limitless 的海賊王圖在這一帶印著 SAMPLE：不拿來比
NEAR_EDGE_MM, READ_AT_MM, END_MM, MIN_SIDE = 8.0, 2.5, 6.0, 8   # 靠邊 8 mm 內、讀在離邊 2.5 mm 處、兩端 6 mm 不用、一邊至少 8 塊

_pics = {}


def _bounds(im):
    """圖裡不透明的範圍（像素邊界座標，次像素）：檔案常有一欄半透明、一列全空，檔案大小不是卡片的大小。"""
    h, w = im.shape[:2]
    if im.shape[2] < 4:
        return 0.0, 0.0, float(w), float(h)
    a = im[..., 3] / 255.0
    row, col = np.median(a[h // 4:3 * h // 4], 0), np.median(a[:, w // 4:3 * w // 4], 1)
    gone = lambda v: float((1 - v).sum())
    return gone(row[:w // 2]), gone(col[:h // 2]), w - gone(row[w // 2:]), h - gone(col[h // 2:])


def corner_de(im):
    """四個角的角落（離兩邊各 0.4 mm，圓角外面）和旁邊的邊框（離邊 0.4 mm、離角 5–10 mm）差多少 ΔE（取最小的那個角）。角落是透明的算 100。"""
    x0, y0, x1, y1 = _bounds(im)
    sx, sy = (x1 - x0) / CARD_W_MM, (y1 - y0) / CARD_H_MM
    lab = cv2.cvtColor(im[..., 2::-1].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    px = lambda x, y: (np.clip((y0 + np.asarray(y) * sy).astype(int), 0, im.shape[0] - 1), np.clip((x0 + np.asarray(x) * sx).astype(int), 0, im.shape[1] - 1))
    out, run = [], np.arange(5, 10, 0.2)
    for cx, fx in ((0.4, lambda v: v), (CARD_W_MM - 0.4, lambda v: CARD_W_MM - v)):
        for cy, fy in ((0.4, lambda v: v), (CARD_H_MM - 0.4, lambda v: CARD_H_MM - v)):
            at = px([cx], [cy])
            if im.shape[2] == 4 and im[at][0, 3] < 128:
                out.append(100.0)
                continue
            edge = np.vstack([lab[px(fx(run), np.full(len(run), cy))], lab[px(np.full(len(run), cx), fy(run))]])
            out.append(float(np.linalg.norm(lab[at][0] - np.median(edge, 0))))
    return min(out)


def _whole_frame(c):
    """正面有沒有整圈的印刷框：四邊都找到線，而且左＋右和上＋下差不多寬（WHOLE_DIFF_MM；印偏只會移動框，不會改變總寬）。"""
    return c["ok"] and abs(np.subtract(*(sum(c["sides"][s]["width_mm"] for s in pair) for pair in AXES.values()))) <= WHOLE_DIFF_MM


def _full_lines(c, part, ax):
    """centering.measure 在這個方向的兩條框線，能不能當成印刷框：四邊都找到，或只露出一段的那個找法（part，線外面要是單一顏色）也停在同一對線上。
    沒有框的卡，只有相對的兩邊「找到」線的，多半是圖案裡兩條不相干的線（修復輪：畫出來的 OP13-012、S8b 234 上下讀成 72.5、78.5，真的是 50）。"""
    a, b = (c["sides"][s] for s in AXES[ax])
    if a["ok"] and b["ok"] and (c["ok"] or part and all(abs(q["width_mm"] - p["width_mm"]) < centering.PART_SAME_MM for q, p in zip((a, b), part))):
        return a, b
    return None


def load_picture(path, sample=False):
    """一張官方圖 → {"target": 對齊用, "cropped", "frame": {軸: {"mm": 圖自己的框偏多少, "border": 一邊寬} 或 None}, "img": 圖本身（warp 到照片上，給 rim 比印刷）}。sample = 圖上有 SAMPLE 浮水印。"""
    key = str(path)
    if key in _pics:
        return _pics[key]
    im = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:                                # 16 位元的 PNG
        im = (im // 257).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = _bounds(im)
    rgb = im[..., :3]
    if im.shape[2] == 4:                                     # 透明的圓角補成旁邊的顏色：不然角落會變成一塊假的圖案
        gone = cv2.dilate((im[..., 3] < 250).astype(np.uint8), np.ones((3, 3), np.uint8))
        rgb = cv2.inpaint(rgb.copy(), gone, 3, cv2.INPAINT_TELEA)
    w, h = reference._size()
    A = np.array([[(x1 - x0) / CARD_W_MM / P, 0, x0 - 0.5], [0, (y1 - y0) / CARD_H_MM / P, y0 - 0.5]])
    img = cv2.warpAffine(rgb[..., ::-1].astype(np.float32) / 255, A, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE).clip(0, 1)
    y, x = np.mgrid[0:h, 0:w] / P
    dx, dy = np.maximum(np.maximum(3 - x, x - (CARD_W_MM - 3)), 0), np.maximum(np.maximum(3 - y, y - (CARD_H_MM - 3)), 0)
    ok = ~((dx > 0) & (dy > 0) & (np.hypot(dx, dy) > 2.8))
    if sample:
        ok &= (y <= SAMPLE_MM[0]) | (y >= SAMPLE_MM[1])
    t = reference._target(reference._ln(img), reference._half(img), ok)
    j = np.clip(t["kp"] * 2, 0, [w - 1, h - 1]).astype(int)
    use = ok[j[:, 1], j[:, 0]]
    t["kp"], t["desc"] = t["kp"][use], t["desc"][use]
    loc, frame = {"Hinv": np.diag([P, P, 1.0]), "px_per_mm": P}, {}
    c = centering.measure(img, loc)
    for ax in AXES:
        part = None if c["ok"] else centering.partial_axis(img, loc, ax)
        s = _full_lines(c, part, ax) or part
        off = (s[0]["width_mm"] - s[1]["width_mm"]) / 2 if s else None
        frame[ax] = {"mm": off, "border": (s[0]["width_mm"] + s[1]["width_mm"]) / 2} if s and abs(off) <= PICTURE_WORST_MM else None
    if len(_pics) >= reference.REF_CACHE:
        _pics.pop(next(iter(_pics)))
    _pics[key] = {"target": t, "cropped": corner_de(im) < CROP_DE, "frame": frame, "img": (img * 255 + 0.5).astype(np.uint8)}
    return _pics[key]


def _points(img, t, al):
    """對齊以後每個小塊的對應點：b = 官方圖 mm，a = 照片卡片 mm，w = 權重，M = 方向權重。"""
    b = np.array([[p[0], p[1]] for p in t["patches"]], np.float64) / P
    M = np.stack([p[3] for p in t["patches"]])
    bp = reference._bandpass(reference._ln(img))
    d, q = reference._match(reference._warp(bp, al["to_photo"]), t["patches"], int(round(reference.SEARCH_MM[-1] * P)))
    a = reference._poly(al["to_photo"], b[:, 0] + d[:, 0] / P, b[:, 1] + d[:, 1] / P)
    return b, a, np.where(q > reference.MIN_NCC, q - reference.MIN_NCC, 0.0), M


def _robust(X, y, w):
    """加權最小平方，離群的小塊權重降低（柯西）。"""
    wt = w.copy()
    for _ in range(8):
        s = np.sqrt(wt)
        p = np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]
        r = y - (X * p).sum(1)
        wt = w / (1 + (r / (2 * max(0.01, 1.4826 * float(np.median(np.abs(r[w > 0])))))) ** 2)
    return p


def _scales(b, a, w, M):
    """照片 mm ÷ 官方圖 mm：(左右, 上下)。穩健的仿射擬合。"""
    X = np.zeros((len(b), 2, 6))
    X[:, 0, :2], X[:, 0, 4], X[:, 1, 2:4], X[:, 1, 5] = b, 1, b, 1
    MX, Ma, wt = np.einsum("nij,njk->nik", M, X), np.einsum("nij,nj->ni", M, a), w.copy()
    for _ in range(5):
        s = np.sqrt(wt)
        p = np.linalg.lstsq((MX * s[:, None, None]).reshape(-1, 6), (Ma * s[:, None]).reshape(-1), rcond=None)[0]
        r = np.linalg.norm(np.einsum("nij,j->ni", MX, p) - Ma, axis=1)
        wt = w / (1 + (r / (2 * max(0.01, 1.4826 * float(np.median(r[w > 0]))))) ** 2)
    return float(np.hypot(p[0], p[2])), float(np.hypot(p[1], p[3]))


def _side_gain(b, a, w, M, loc, side):
    """這一邊靠邊的印刷：照片裡離真正的切邊多遠 − 官方圖裡離圖邊多遠（mm，讀在離邊 READ_AT_MM 處）。小塊太少回傳 None。"""
    ax = 0 if side in ("left", "right") else 1
    size, length = (CARD_W_MM, CARD_H_MM) if ax == 0 else (CARD_H_MM, CARD_W_MM)
    depth = lambda q: q[:, ax] if side in ("left", "top") else size - q[:, ax]
    k, al = depth(b), b[:, 1 - ax]
    m = (k < NEAR_EDGE_MM) & (al > END_MM) & (al < length - END_MM) & (w > 0) & (M[:, ax, ax] > 0.5)
    if m.sum() < MIN_SIDE:
        return None
    edge = card.edge_offset(loc, side, a[m][:, 1 - ax]) if "edge_curve" in loc else 0.0
    X = np.c_[np.ones(m.sum()), (k[m] - READ_AT_MM) / 3, (al[m] - length / 2) / 30]
    return float(_robust(X, depth(a[m]) + edge - k[m], w[m])[0])


def compare(img, loc, entries):
    """轉正的照片（reference._work）和這張卡的官方圖（每個版本一張）。entries = [{"id", "path", "sample"}]。
    回傳 {"id", "share", "inliers", "sx", "sy", "mm": {軸: 印刷偏多少或 None}, "frame": 圖自己的框, "why": 不能用的原因或 None}。"""
    tried, cropped = [], False
    for e in entries:
        try:
            pic = load_picture(e["path"], e.get("sample", False))
        except Exception:                                    # 空白的圖（網站的「沒有圖」）、打不開的檔：當成沒有這一張，不能讓整面算不出來
            continue
        if pic["cropped"]:
            cropped = True
            continue
        al = reference._align(img, pic["target"])
        tried.append((al["patches"] / len(pic["target"]["patches"]) if al else 0.0, al, pic, e))
    tried.sort(key=lambda x: -x[0])
    if not tried:
        return {"why": "cropped" if cropped else "no_picture"}
    share, al, pic, e = tried[0]
    out = {"id": e["id"], "share": round(share, 3), "inliers": al["inliers"] if al else 0, "why": None}
    if al is None or al["turned"] or share < GATE_SHARE or al["inliers"] < GATE_INLIERS:
        return dict(out, why="no_match")
    if len(tried) > 1 and share < GATE_RATIO * tried[1][0]:
        return dict(out, why="several" if tried[1][0] >= GATE_SHARE else "no_match")
    b, a, w, M = _points(img, pic["target"], al)
    out["sx"], out["sy"] = _scales(b, a, w, M)
    g = {s: _side_gain(b, a, w, M, loc, s) for s in SIDES}
    out["mm"] = {ax: None if g[p] is None or g[q] is None else (g[p] - g[q]) / 2 for ax, (p, q) in AXES.items()}
    out["frame"] = pic["frame"]
    out["print"] = reference._warp(pic["img"], al["to_target"], local=al["local"])     # 官方圖搬到照片的卡片座標（掃光切邊的白是不是印刷：rim.find）
    return out


# ---------------------------------------------------------------- 正面、背面

def _measured_axis(c, loc, ax, front):
    """rung frame：這個方向兩邊的整條框都量到（能不能當成框由呼叫的人先判）。"""
    a, b = (c["sides"][s] for s in AXES[ax])
    border = (a["width_mm"] + b["width_mm"]) / 2
    if c["ok"]:
        pct, sg = c["left_pct" if ax == "lr" else "top_pct"], c[ax + "_sigma"]
    else:
        _, sg, pct = centering.axis_ratio(c["sides"], loc, ax)
    r = record(ax, (a["width_mm"] - b["width_mm"]) / 2, sg * border / 50, border, "soft" if c.get("soft") else "frame", "cap", front=front)
    r["pct"], r["sigma"] = pct, sg                           # 和 measure 的數字一模一樣，不經過 mm 再換回來
    return finish(ax, r, front)


def settle(c, axes, reason=None):
    """每個方向的記錄放進 centering 那一份：兩個方向都算進上限才是 ok（和以前一樣有全部的比例）；不然拿掉整面的比例，只留每個方向自己的。"""
    if all(r["use"] == "cap" for r in axes.values()):
        if c.get("ok"):
            return dict(c, axes=axes)
        sides = {s: dict((c.get("sides") or {}).get(s) or {}, width_mm=r["border_mm"] + k * r["mm"])     # 每邊的邊框寬照算進上限的那個讀數
                 for ax, r in axes.items() for s, k in zip(AXES[ax], (1, -1))}
        return dict(centering.fill({"sides": sides}, {ax: (r["pct"], r["sigma"]) for ax, r in axes.items()}, "中"), axes=axes)
    return {"sides": c.get("sides"), "ok": False, "confidence": "低", "axes": axes,
            "reason": reason or _reason(axes)}


def drop_lost(c, lost):
    """printmatch：照片裡確認不了切邊的邊，那個方向不量，量到的比例也不留。"""
    if not lost or not c.get("axes"):
        return c
    return dict({k: c[k] for k in ("flip", "picture") if k in c}, **settle(c, {ax: none(ax, "edge_lost") if set(pair) & set(lost) else c["axes"][ax] for ax, pair in AXES.items()}))


def _reason(axes):
    why = {r["why"] for r in axes.values()}
    if why in ({"outline"}, {"edge_lost"}):
        return NO_WHY[why.pop()]                             # 兩個方向同一句：只講一次
    return "；".join(r["text"] for r in axes.values() if r["use"] != "cap")


def back(rgb, loc, design):
    """背面：先找清楚的框；不是英文寶可夢的卡背、又找不到四邊的框時，照漸層邊框量。
    日文寶可夢卡背是漸層，清楚的框量法在上面只會停在別的線上，直接用漸層的。"""
    c = centering.measure(rgb, loc, face="back" if design == "pokemon-en" else None)
    if design == "pokemon-ja" or not c["ok"] and design != "pokemon-en":
        soft = centering.soft_back(rgb, loc)
        c = soft if soft["ok"] or design == "pokemon-ja" else c
    def trusted(ax):                                         # 只有一個方向找到兩條線的：漸層的每一邊自己檢查過；英文卡背要總寬在正常範圍；別種不知道總寬，不算
        a, b = (c["sides"][s] for s in AXES[ax])
        lo, hi = centering.BACK_SUM_MM[ax]
        return a["ok"] and b["ok"] and (c["ok"] or c.get("soft") or design == "pokemon-en" and lo <= a["width_mm"] + b["width_mm"] <= hi)
    axes = {ax: _measured_axis(c, loc, ax, False) if trusted(ax) else none(ax, "no_frame") for ax in AXES}
    return settle(c, axes, c.get("reason"))


def front(rgb, loc, exif, game=None, entries=(), lookup=None):
    """正面：外緣檢查（照片鏡射兩次）→ 每個方向走梯子。entries = 這張卡的官方圖（reference.pictures），lookup = 沒有圖的原因。
    回傳 centering.measure 的欄位，多了 axes、flip（外緣檢查）、picture（官方圖比對，沒有圖是 {"why"}）。"""
    c = centering.measure(rgb, loc)
    # 照印刷找的外框（printmatch）：鏡射以後 card.locate 一樣找不到，沒有東西可以比；四邊都不算切邊，置中之後會拿掉（drop_lost）
    moves = [dict.fromkeys(SIDES, 0.0)] * 2 if loc.get("print_match") else card.flip_moves(rgb, exif, loc)
    worst = {s: None if None in moves else max(abs(m[s]) for m in moves) for s in SIDES}   # None = 鏡射以後根本對不回來
    failed = [s for s in SIDES if worst[s] is None or worst[s] > card.FLIP_MM]
    img = reference._memo(rgb, loc)["img"]
    pic = compare(img, loc, entries) if entries else {"why": lookup or "no_picture"}
    reference._memo(rgb, loc)["print"] = pic.get("print")
    scaled = pic["why"] is None and not all(SCALE[0] <= pic[k] <= SCALE[1] for k in ("sx", "sy"))
    if scaled or pic["why"] is None and not _fits(pic, moves if failed else []):
        pic["why"] = "scale"                                 # 外緣（或圖）不對：不拿官方圖給讀數，也不拿來對別的讀數
    flip = {"moves_mm": worst, "failed": failed, "ok": not failed}
    if len(failed) > 1 or scaled and failed:
        out = settle(c, {ax: none(ax, "outline") for ax in AXES}, NO_WHY["outline"])
    else:
        axes = {ax: _front_axis(rgb, loc, c, pic, game, ax) for ax in AXES}
        for ax, r in axes.items():                           # 大小對不上、外緣鏡射以後又沒有動：不知道是圖被裁過還是外緣偏了，照片裡的框照樣給讀數，但不算進分數
            if pic["why"] == "scale" and r["use"] == "cap":
                r.update(use="show", why="scale")
                finish(ax, r)
        dots = [ax for ax, r in axes.items() if r["use"] == "cap" and r["source"] == "frame" and any(_dotted(rgb, loc, s, c["sides"][s]) for s in AXES[ax])]
        for ax in dots:                                      # 第 20 輪 Q-044：有一邊是一排點，不是框：這個方向不算（和官方圖對得上也不算）；另一個方向也不再是整圈框，照下面 G-1
            axes[ax].update(use="show", why="dotted")
            finish(ax, axes[ax])
        for ax, r in axes.items():                           # 第 14b 輪 G-1：正面沒有整圈印刷框、也沒有官方圖說這個方向是對的：線可能是圖案裡的，只給人看
            if r["use"] == "cap" and (dots or not _whole_frame(c)) and r["source"] != "picture_frame" and "other" not in r:
                r.update(use="show", why="unchecked")
                finish(ax, r)
        axes = _uneven(axes)
        for s in failed:
            ax = next(a for a, pair in AXES.items() if s in pair)
            axes[ax] = _shaky(axes[ax], ax, s, moves, pic)
        out = settle(c, axes)
    return dict(out, flip=flip, picture={k: v for k, v in pic.items() if k not in ("frame", "print")})


def _dotted(rgb, loc, side, q):
    """第 20 輪 Q-044：這一邊選到的線是一排點（照片糊、線又淡的時候，有一點像就不算）。"""
    blur = float(np.median([e["edge_width_px"] for e in loc["edges"].values()])) / loc["px_per_mm"] if "edges" in loc else 0.0
    soft = blur > quality.LOW_EDGE_WIDTH_MM and q["step_de"] < PALE_DE
    return any(v > (low if soft else lim) for v, (_, lim, low) in zip(_dots(rgb, loc, side, q), DOTS))


def _dots(rgb, loc, side, q):
    """沿著線每 0.05 mm 量一次裡外差多少顏色（除以整條的中位數，沿邊不平滑），拿掉慢變化（DOTS 的兩種長度各一次）；
    回傳每隔固定距離（0.8–5 mm，兩倍的距離也要對得上）重複的那一部分各有多強。圖案、閃膜也會讓線忽強忽弱，可是不會照固定的距離來。"""
    pos, offs, lab, _ = centering._strip(rgb, loc, side)
    n, k = len(pos), np.arange(2, 12)                        # 線的裡外各 0.04–0.22 mm
    j = np.rint((q["width_mm"] + q["tilt_mm_per_mm"] * (pos - pos.mean()) - offs[0]) / centering.STEP_MM).astype(int)[:, None]
    at = lambda i: lab[np.arange(n)[:, None], np.clip(i, 0, len(offs) - 1)].mean(1)
    v = np.linalg.norm(at(j + k) - at(j - k), axis=1)
    v /= max(float(np.median(v)), 1e-3)
    out, lag = [], np.arange(16, 101)
    for w, *_ in DOTS:
        h = np.clip(v - median_filter(v, w, mode="nearest"), -1, 1)
        a = np.fft.irfft(np.abs(np.fft.rfft(h - h.mean(), 2 * n)) ** 2)[:n] / np.arange(n, 0, -1)  # 自相關：每個距離的重複
        out.append(float(np.sqrt(max(np.minimum(a[lag], np.maximum(np.maximum(a[2 * lag - 1], a[2 * lag]), a[2 * lag + 1])).max(), 0))))
    return out


def _uneven(axes, lr_mm=None):
    """第 15 輪 E：左右的框加起來超過 UNEVEN_MM：不是裁歪，是設計，照片裡的框只給人看。和官方圖比過、對得上的方向（other）照算。lr_mm：左右加起來多寬（不給就照記錄）。"""
    own = lambda r: r["source"] in ("frame", "partial") and ("other" not in r or r["why"] == "disagree")
    lr = axes["lr"]
    if not own(lr) or (lr_mm or 2 * lr["border_mm"]) <= UNEVEN_MM:
        return axes
    return {ax: finish(ax, dict(r, use="show", why="uneven")) if own(r) else r for ax, r in axes.items()}


def recheck(c):
    """第 16 輪 Q-037：第 15 輪以前存的正面置中照 _uneven 再判一次（更早的沒有 axes：兩個方向都是照片裡的整條框）。沒有變就回傳原來那一份。"""
    axes = c.get("axes") or ({ax: _measured_axis(c, None, ax, True) for ax in AXES} if c.get("ok") and c.get("sides") else {})
    if not all(axes.get(ax) for ax in AXES):
        return c
    s, lr = c.get("sides") or {}, axes["lr"]
    moved = lr["why"] == "outline_side" and lr["source"] == "frame" and "left" in s and "right" in s   # 記錄裡的寬已經照外緣移過（_shaky），規則看的是移以前的：sides 還是量到的
    new = _uneven(axes, s["left"]["width_mm"] + s["right"]["width_mm"] if moved else None)
    if all(new[ax]["use"] == axes[ax]["use"] for ax in AXES):
        return c
    return dict({k: c[k] for k in ("flip", "picture") if k in c}, **settle(c, new))


def _fits(pic, moves):
    """照片、鏡射以後的外緣裡，至少有一個和官方圖的左右、上下比例對得上。"""
    return any(abs(_xy(pic, o) - 1) <= SCALE_XY for o in [dict.fromkeys(SIDES, 0.0)] + moves)


def _xy(pic, o):
    """外緣各往外 o mm 時，印刷 ÷ 官方圖的左右比例和上下比例差多少（1 = 一樣）。"""
    return (pic["sx"] * CARD_W_MM / (CARD_W_MM + o["left"] + o["right"])) / (pic["sy"] * CARD_H_MM / (CARD_H_MM + o["top"] + o["bottom"]))


def _front_axis(rgb, loc, c, pic, game, ax):
    """整條框 → 一段框 → 官方圖。照片裡的框（整條、一段）和官方圖比出來的差超過兩個（合起來的）標準差時只給人看：沒有框的卡上，圖案裡的線也會被當成框。"""
    part, by_pic = None if c["ok"] else centering.partial_axis(rgb, loc, ax), None
    wide = lambda mm: float(np.hypot(mm, centering.aspect_off(loc, ax) / 2))      # 寬高比不對：和整條框一樣，那一邊可能偏的量算進誤差
    if pic["why"] is None and pic["mm"][ax] is not None:
        d, own = pic["mm"][ax], pic["frame"][ax] if game != "onepiece" else None  # 海賊王：只查得到英文版的圖，同一個圖的別的印刷也過得了門，框偏多少不一樣
        by_pic = (record(ax, d + own["mm"], wide(SIGMA_MM["picture_frame"][ax]), own["border"], "picture_frame", "cap") if own else
                  record(ax, d, wide(SIGMA_MM["picture"][ax]), BORDER_MM.get(game), "picture", "show"))
    if _full_lines(c, part, ax):
        r = _measured_axis(c, loc, ax, True)
    elif part:
        a, b = part
        border = (a["width_mm"] + b["width_mm"]) / 2
        pp = centering.PART_SIGMA_PP[min(a["support_mm"], b["support_mm"]) >= centering.PART_LONG_MM]
        r = record(ax, (a["width_mm"] - b["width_mm"]) / 2, wide(pp * border / 50), border, "partial", "cap")
        r["partial"] = dict(zip(AXES[ax], part))
    else:
        return by_pic or none(ax, pic["why"] or "few_patches")
    if by_pic and by_pic["pct"] is not None:
        r["other"] = {k: by_pic[k] for k in ("pct", "sigma", "mm", "source")}
        if abs(r["mm"] - by_pic["mm"]) > 2 * np.hypot(r["sigma_mm"], by_pic["sigma_mm"]):
            r.update(use="show", why="disagree")
            finish(ax, r)
    return r


def _shaky(r, ax, side, moves, pic):
    """一邊的外緣不可靠：這個方向只給人看。三個可能的外緣（照片、兩個鏡射）裡，官方圖的左右、上下比例對不上的拿掉；
    原本那個留著就用原本的讀數，不然移到剩下的中間。標準差至少 SIDE_FAIL_MM，或剩下的差距的一半。"""
    if r["use"] == "none":
        return r
    outlines = [dict.fromkeys(SIDES, 0.0)] + moves
    if "sx" in pic:
        outlines = [o for o in outlines if abs(_xy(pic, o) - 1) <= SCALE_XY]
        if not outlines:
            return none(ax, "outline")
    v = [o[side] for o in outlines]
    out = 0.0 if 0.0 in v else (min(v) + max(v)) / 2         # 這一邊的外緣往外多少 mm：那一邊的邊框就寬多少
    mm = r["mm"] + (out if side in ("left", "top") else -out) / 2
    border = r["border_mm"] if r["border_mm"] is None or r["source"] == "picture" else r["border_mm"] + out / 2
    why = r["why"] if r["why"] in ("unchecked", "uneven", "dotted") else "outline_side"      # 沒有核對過的線：還是要說「可能不是印刷框」，不能變成一段印刷框
    new = record(ax, mm, max(SIDE_FAIL_MM, (max(v) - min(v)) / 2, r["sigma_mm"]), border, r["source"], "show", why)
    return dict(r, **new)


def widen(c, sigma_mm):
    """隔著評級盒：每一邊的外緣多 sigma_mm 的誤差（和原本的平方相加）。讀數不變。"""
    if not c.get("axes"):
        return c
    axes = {}
    for ax, r in c["axes"].items():
        if r["use"] != "none":
            r = dict(r, sigma_mm=float(np.hypot(r["sigma_mm"], sigma_mm / np.sqrt(2))))
            if r["sigma"] is not None:
                r["sigma"] = c[ax + "_sigma"] if c.get("ok") else float(np.hypot(r["sigma"], 50 * sigma_mm / np.sqrt(2) / r["border_mm"]))
            r = finish(ax, r, r["limits"] is not None)
        axes[ax] = r
    out = dict(c, axes=axes)
    if not c.get("ok") and any(r["use"] == "show" for r in axes.values()):
        out["reason"] = _reason(axes)                        # 這一句裡有 ±：跟著變寬
    return out


# ---------------------------------------------------------------- 同一張卡的幾次掃描（1e）

_RANK = ("frame", "soft", "partial", "picture_frame", "picture")


def merge(axes_list, front=True):
    """同一張卡同一面的幾次掃描，每次的 axes → 合起來的 axes：每個方向取到得了的最好那一級，再取那一級各次的中位數；不同級的不平均。
    算進上限的一定排在只給人看的前面：這一次外緣不可靠的方向，用別次補。多掃只會縮小每次之間的差，官方圖自己裁偏多少每次都一樣：picture 的標準差
    不低於 0.14 mm（六張有框的圖的散布）；其他級的不縮（每次之間的差沒有單獨量過）。
    各次差得比誤差大（45 和 55）：兩個不會都對，標準差至少是最高和最低差的一半，不能變成中間一個很有把握的數字。"""
    if front:                                                # 第 15 輪以前存的結果還沒有這條規則：合起來以前補上，不然舊的「算進分數」會贏過新的「不算」
        axes_list = [_uneven(a) if a and all(a.get(ax) for ax in AXES) else a for a in axes_list]
    out = {}
    for ax in AXES:
        rs = [a[ax] for a in axes_list if a and a.get(ax)]
        have = [r for r in rs if r["use"] != "none"]
        if not have:
            out[ax] = dict(rs[-1], n=0) if rs else none(ax, "no_frame")
            continue
        key = lambda r: (r["use"] != "cap", _RANK.index(r["source"]) if r["source"] in _RANK else 0)
        best = min(map(key, have))
        same = [r for r in have if key(r) == best]
        med = lambda k: None if same[0][k] is None else float(np.median([r[k] for r in same]))
        r = dict(same[-1], **{k: med(k) for k in ("pct", "sigma", "mm", "sigma_mm", "border_mm")}, n=len(same))
        if r["source"] == "picture" and r["why"] is None:
            keep = 0.14
            shrink = float(np.sqrt(keep ** 2 + max(r["sigma_mm"] ** 2 - keep ** 2, 0) / len(same)))
            r["sigma"] = None if r["sigma"] is None else r["sigma"] * shrink / r["sigma_mm"]
            r["sigma_mm"] = shrink
        for k, s in (("pct", "sigma"), ("mm", "sigma_mm")):
            if r[k] is not None:
                r[s] = max(r[s], float(np.ptp([x[k] for x in same])) / 2)
        out[ax] = finish(ax, r, front)
    return out
