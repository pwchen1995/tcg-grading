"""找傷痕：把每個地方和它周圍比，差得突然很大的地方就是候選。

全部是固定公式，不用 AI、沒有亂數；量測用的是原始像素（只做一次透視取樣），不先銳化或降噪。
單位 mm；卡片座標左上角 (0,0)、右下角 (63,88)，和 card.locate 一樣。

三個區域，可信度由高到低：
1. 外緣和四個角（_ring_*）：沿著量到的卡片輪廓把最外面一圈「拉直」成一條帶子，
   每個位置和同一邊、同一深度的其他位置比，白出來的就是白邊。
2. 邊框（_band_*）：外緣到印刷框之間是單一顏色，這裡不該有印刷（print_expected = 0）；印在上面的一行小字先拿掉（_border_ink）。
   細尺度找白點、黑點；粗尺度找線狀的痕跡（刮痕、指甲壓痕）。
3. 卡面：到處都是印刷，所以每個候選都要再算「這裡本來就該有印刷」的程度 print_expected；
   沒有參考圖時壓得很狠，卡面上幾乎不出候選。

每個候選有兩個分開的因子：anomaly_strength（和周圍差多少）和 print_expected（0–1），
最後的分數 score = anomaly_strength × (1 − print_expected)²。
反光區（glare）另外回報成「這裡判不了」，裡面的候選不進排名、不算分。
候選分三類：傷痕（damage）、疑似污漬（stain）、污漬或小凹點分不出來（unsure）；後兩類另外列，建議清潔後重拍。
壓痕是光影不是顏色，常常只在某個光線角度看得到：detect_pair() 把同一面的兩張照片一起判，其中一張看到就算。
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from . import card
from .card import CARD_H_MM, CARD_W_MM, CORNER_R_MM, SIDES

PPM_MAX = 40.0        # 工作解析度上限 px/mm（12MP 照片卡片佔滿時約 40；不放大）
MARGIN_MM = 1.0       # 轉正影像四周多留 1 mm
CORNERS = ("TL", "TR", "BR", "BL")
_ZH = {"top": "上邊", "right": "右邊", "bottom": "下邊", "left": "左邊",
       "TL": "左上角", "TR": "右上角", "BR": "右下角", "BL": "左下角"}


def _mblur(x, m, sigma):
    """只用遮罩內的像素做高斯平均（遮罩外不會滲進來）。回傳 (平均, 遮罩的權重)。"""
    w = cv2.GaussianBlur(m, (0, 0), sigma)
    return cv2.GaussianBlur(x * m, (0, 0), sigma) / np.maximum(w, 1e-3), w


def _prep(rgb, loc, ppm=None):
    """轉正（從原圖取樣一次）+ Lab + 卡片遮罩 + 每個像素離真正外緣多深（mm）。ppm 只給檢視用（調低解析度）。"""
    img, ppm = card.rectify(rgb, loc, min(ppm or PPM_MAX, loc["px_per_mm"], PPM_MAX), MARGIN_MM)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    mask = card.card_mask(loc, ppm, MARGIN_MM)
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) / ppm
    h, w = mask.shape
    x = (np.arange(w) / ppm - MARGIN_MM).astype(np.float32)
    y = (np.arange(h) / ppm - MARGIN_MM).astype(np.float32)
    edge_w = float(np.median([s["edge_width_px"] for s in loc["edges"].values()]) / loc["px_per_mm"])
    return {"img": img, "lab": lab, "L": lab[..., 0], "mask": mask, "depth": depth, "ppm": ppm,
            "x": x, "y": y, "edge_w": edge_w}


# ---------------------------------------------------------------- 1. 外緣和四個角：拉直的帶子

RING_OUT_MM = 0.8     # 帶子從輪廓外 0.8 mm 開始（最外面 0.5–0.8 mm 用來確認背景正常）
OUT_STRIP_MM = 0.35   # 白邊往輪廓外最多找 0.35 mm（sylveon_back 右下角的白邊整條在定位輪廓外 0.1–0.3 mm）
RING_IN_MM = 1.5      # 到輪廓內 1.5 mm
REF_MM = (0.6, 1.2)   # 邊框參考色取這個深度（離外緣夠遠，不會混到背景；比最窄的邊框 1.5 mm 淺）
STRIP_MM = 0.4        # 白邊只算最外面 0.4 mm
CORNER_ZONE_MM = 1.5  # 「角」= 圓弧 + 兩邊各 1.5 mm 的直線段
RUN_MM = 10.0         # 和同一邊前後 10 mm 的中位數比
BIN_MM = 0.1          # 白邊長度用 0.1 mm 一格來數（和照片解析度無關）


def _ring_geometry(loc, ppm):
    """沿輪廓順時針走一圈（上邊 → 右上角 → 右邊 → …）。回傳每一點的輪廓位置 (x, y) mm、往卡內的單位向量、分區名、沿輪廓距離。"""
    R, W, H = CORNER_R_MM, CARD_W_MM, CARD_H_MM
    step = 1.0 / ppm
    px, py, nx, ny, name = [], [], [], [], []

    def straight(side):
        n = int(round((( W if side in ("top", "bottom") else H) - 2 * R) * ppm))
        s = R + (np.arange(n) + 0.5) * step
        if side in ("bottom", "left"):
            s = s[::-1]
        off = card.edge_offset(loc, side, s)
        o, z = np.ones(n), np.zeros(n)
        x, y, a, b = {"top": (s, -off, z, o), "right": (W + off, s, -o, z),
                      "bottom": (s, H + off, z, -o), "left": (-off, s, o, z)}[side]
        px.append(x); py.append(y); nx.append(a); ny.append(b); name.extend([side] * n)

    def arc(c):
        cx, cy, a0 = card._ARC[c]
        n = int(round(np.pi / 2 * R * ppm))
        ang = (np.arange(n) + 0.5) * 90.0 / n
        cc = loc["corner_curve"][c]
        # 磨白的角，定位的射線有的停在白邊外側、有的停在內側（鋸齒）：取外側的包絡，白邊才會算在卡內。
        # 用定位量到的原始半徑（radius_raw_mm）：card 的 radius_mm 取了整段凸包，外緣會再往外 0.1–0.15 mm，
        # 白邊有一部分就落到 STRIP_MM 外面（舊照片背面右上角的分數 5.52 → 3.28，用原始半徑是 5.25）
        rad = np.interp(ang, cc["angle_deg"], ndi.grey_closing(np.asarray(cc.get("radius_raw_mm", cc["radius_mm"])), size=3))
        a = np.deg2rad(a0 + ang)
        px.append(cx + rad * np.cos(a)); py.append(cy + rad * np.sin(a))
        nx.append(-np.cos(a)); ny.append(-np.sin(a)); name.extend([c] * n)

    for side, c in zip(SIDES, ("TR", "BR", "BL", "TL")):
        straight(side)
        arc(c)
    name = np.array(name)
    zone = name.copy()                                       # 角的分區往兩邊的直線段各延伸 CORNER_ZONE_MM
    k = int(round(CORNER_ZONE_MM * ppm))
    for c in CORNERS:
        i = np.nonzero(name == c)[0]
        zone[np.arange(i[0] - k, i[-1] + k + 1) % len(name)] = c
    return {"x": np.concatenate(px), "y": np.concatenate(py), "nx": np.concatenate(nx), "ny": np.concatenate(ny),
            "zone": zone, "step": step}


def _ring_sample(rgb, loc, g, ppm):
    """帶子影像（Lab）：列 = 深度（負 = 卡外），欄 = 沿輪廓的位置。直接從原圖取樣一次。"""
    d = np.arange(-RING_OUT_MM, RING_IN_MM, 1.0 / ppm)
    xm = g["x"][None, :] + d[:, None] * g["nx"][None, :]
    ym = g["y"][None, :] + d[:, None] * g["ny"][None, :]
    xi, yi = card.to_image(loc["Hinv"], xm, ym)
    out = cv2.remap(rgb, xi.astype(np.float32), yi.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2Lab), d


def _run_median(a, block, win):
    """沿帶子（最後一軸，頭尾相接）的移動中位數：先每 block 欄取中位數，再取 win 個區塊的中位數，內插回原來的長度。"""
    n = a.shape[-1]
    nb = max(1, n // block)
    idx = np.linspace(0, n, nb + 1).astype(int)
    med = np.stack([np.median(a[..., i:j], axis=-1) for i, j in zip(idx[:-1], idx[1:])], -1)
    med = ndi.median_filter(med, size=(1,) * (a.ndim - 1) + (win,), mode="wrap")
    centre = (idx[:-1] + idx[1:]) / 2.0
    f = lambda v: np.interp(np.arange(n), centre, v, period=n)
    return np.apply_along_axis(f, -1, med).astype(np.float32)


def _lower_sigma(res, block, win):
    """每個深度、每段位置的雜訊標準差，只用比中位數低的那一半估（白邊只會讓亮度變高，不會把自己的門檻拉高）。"""
    n = res.shape[-1]
    nb = max(1, n // block)
    idx = np.linspace(0, n, nb + 1).astype(int)
    low = np.maximum(-res, 0)
    q = np.stack([np.percentile(low[..., i:j], 75, axis=-1) for i, j in zip(idx[:-1], idx[1:])], -1) / 0.6745
    q = ndi.median_filter(q, size=(1, win), mode="wrap")
    centre = (idx[:-1] + idx[1:]) / 2.0
    return np.apply_along_axis(lambda v: np.interp(np.arange(n), centre, v, period=n), -1, q).astype(np.float32)


Z_WHITE = 4.0         # 白邊：比同一邊同深度的中位數白 4 個標準差以上
DE_WHITE = 5.0        # 而且至少白 5 個 ΔE（低於這個肉眼看不出來）
MIN_WHITE_MM2 = 0.01  # 一塊白邊至少 0.01 mm²（0.1 × 0.1 mm，40 px/mm 時是 16 個像素；沒有另外做掃描）
GAP_MM = 0.3          # 沿邊相距 0.3 mm 以內的白邊算同一塊
DARK_BG_DL = 3.0      # 背景至少比邊框暗 3 個 L* 才算「深色背景」（這時模糊混色只會變暗，不會假裝成白邊）
BG_SAME_DE = 6.0      # 背景和邊框的色差不到 6 ΔE：當成同色（混色不會假裝成白邊）
SEP_MIN = 0.3         # 白色至少要有 30% 不在「邊框→背景」的混色線上才判（藍框配灰桌 0.44、配木紋 0.5 以上；白紙背景約 0）
TEX_RUN_MM = 10.0     # 背景花紋看前後各 5 mm
TEX_K = 1.5           # 門檻至少是背景花紋偏白量的 1.5 倍（合成木紋背景的乾淨卡：沒有這一條有 2 個假白邊共 8.4 mm，加了 0 個；只試了 1.5 這一個值）
GLARE_COL = 0.5       # 這個位置往內 0.5 mm 的地方是反光區：這一段外緣不判
# 邊框上的「白霧」反光（_band_glare，平滑變亮、沒有顆粒）裡，外緣照樣判，但換一套比法：
# 白霧沿著邊慢慢變亮，和前後 10 mm 比會整段偏白，所以只和前後 VEIL_RUN_MM 比；白霧裡的亮點（閃粉、反光顆粒）
# 和磨白一樣白，所以門檻至少要是「同一段、往內 0.6–1.5 mm 那一帶最亮的 1% 」的 SPARK_K 倍：磨白只在最外圈，亮點到處都有。
# 實測（out/build/wf5/detect/item1_*.txt）：NEW 背面白霧 1887 個位置，只在左上角、右上角找到白邊（和 OLD 同一個位置，卡主確認是磨白），
# 三條被白霧蓋住的邊 0 個；APP 正面白霧 1531 個位置 0 個。SPARK_K 試了 1.0（多 2 個 0.1 mm 的小點）、1.5、2.0、2.5（角的白邊變短），
# VEIL_RUN_MM 試了 2.5、3.5、5.5、10.5 mm，結果的位置都一樣。有顆粒的反光（_glare）和閃膜邊框照舊不判（UMB1 背面右邊的閃膜帶
# 用同一套比法會出 11 個 0.1–0.3 mm 的點，真假不知道）。
# 外緣上的白，形狀分兩種：磨白、缺口沿著邊拉長（主軸長 ÷ 寬 ≥ 2.3；Sylveon 背面卡主確認的 4 個角和右邊、下邊的缺口，
# OLD/NEW 共 17 個，最低 2.3，角最低 2.8）；一個孤立的小圓點（Umbreon 背面左下 4 mm 那一點，兩次拍攝 1.3、1.2，長 0.59、0.45 mm）
# 可能是灰塵，也可能是小缺口，改列「分不出來」（class unsure），不當成確定的傷。量測見 out/build/wf5/detect/item3_ring_shapes.txt。
# 代價：OLD 背面右邊 76.7 mm 那一點（同一個位置在 NEW 是 0.62 × 0.23 mm、比例 2.7 的缺口）在 OLD 只量到 0.31 × 0.24 mm，會變成「分不出來」。
# 只改列分數到 RIM_SPECK_MIN_SCORE（= grade.BLOCK_SCORE）的：弱的小點本來就只列在「很弱的候選」，不會讓判定變成「要先確認」，
# 改列反而把真的小缺口藏進污漬清單（OLD 背面右邊 76.7 mm，卡主確認是傷，分數 2.11）。實測所有真實輸入（out/build/wf5/fix/rim_speck.txt）：
# 形狀像孤立小圓點的 7 個裡，分數到 3 的只有 Umbreon 背面左下那一點（6.47、4.00）；其他 5 個（2.06–2.79）照第 4 輪留在「很弱的傷痕候選」。
RIM_SPECK_MIN_SCORE = 3.0
# 第 5b 輪：卡主 2026-12-19 確認 Umbreon 背面左下那一點是真的小缺口（兩次獨立拍攝同一個位置）。所以孤立的小圓點要再分：
# 最外面碰到量到的輪廓（depth_mm 的最小值 ≤ RIM_ON_EDGE_MM，負 = 在輪廓外）= 切邊上的小缺口，算傷（kind "edge nick"）；
# 沒碰到輪廓、整個在邊框上 = 照舊「分不出來」（灰塵或白點）。實測所有真實輸入的孤立小圓點（out/build/wf5b/fix/rim_nick.txt）：
# 碰到切邊的 3 個最外面在 −0.271（OLD 背面右邊 76.7 mm，卡主確認的缺口，分數 2.11）、−0.144、−0.132 mm（Umbreon 左下兩次）；
# 沒碰到的 3 個（back_landscape 左邊，分數 2.06–2.79）在 +0.062、+0.095、+0.228 mm。0.0 = 「碰到輪廓」本身，兩群各離它 0.13 和 0.06 mm。
RIM_ON_EDGE_MM = 0.0
# 切邊被光照到：外緣上只有一兩個像素厚的一條亮線（往卡內的深度範圍不到 LIT_EDGE_SPAN_MM），是切邊的斜面或紙芯反光，不是磨白。
# 實測所有真實輸入（out/build/wf5/fix/lit_edge.txt）：卡主確認的 Sylveon 背面磨白和缺口（OLD/NEW/back_landscape 共 19 個）
# 深度範圍最小 0.151 mm（OLD 左上角 3.1 mm 那一段）；UMB2 背面右邊那條一路亮著的線 0.096、0.000 mm（5.83、3.73）。
# 0.12 取兩群中間。也會拿掉兩個真假不知道的弱候選：OLD 背面右邊 59.9 mm（2.46，白霧裡）、back_landscape 上邊 40.3 mm（2.01）。
# 這種候選當成反光區裡的（不算分、不進排名），那一段外緣照樣算有判。
LIT_EDGE_SPAN_MM = 0.12
# 第 7e 輪：切邊被照到的另一種樣子：直邊上一路細細的一條亮線（Umbreon 背面右邊），拿掉舊遮罩以後一段一段被報成白邊。
# 切邊的側面在照片上最多只有卡片厚度（約 0.3 mm）× sin(傾斜角) 寬，所以看「每一個位置的白有多厚」的中位數：
# 不到 LIT_THICK_MM 的，在直邊上（角不算：角的磨白是一圈，每個位置都可能很薄）當成切邊被照到。內帶的一塊也一樣（外框偏 3 px 時，
# 7651 正面右邊 5.9 mm 的切邊亮線 0.135 mm 被內帶報成白邊）。實測 20 面（out/build/wf7e/mask/lit_edge.txt）：卡主確認的直邊缺口
# 461a、927c 背面右邊 77 mm 0.239、0.186 mm，Umbreon 左下 0.26、0.31 mm，內帶找到的角 0.18、0.24 mm；Umbreon 背面右邊的亮線
# 0.077–0.116 mm（2651 的 0.048、0.095 mm 舊規則已經拿掉）。0.15 取兩群中間
LIT_THICK_MM = 0.15
RIM_SPECK_LEN_MM = 0.8
RIM_SPECK_RATIO = 2.0
RIM_SPECK_GAP_MM = 1.0   # 1 mm 內還有別的白邊：是一串缺口或磨白的一部分，不算孤立
VEIL_RUN_MM = 3.5
SPARK_K = 1.5
SPARK_ROWS_MM = (0.6, 1.5)
SPARK_ALONG_MM = 2.0
VEIL_HEADROOM = 0.5   # 亮點門檻高到連「整片白紙」的一半都過不了的地方：白霧太濃，照舊不判
# 第 7d 輪：最外圈裡面那一帶（內帶）。背景只會靠模糊滲進卡片：每一區（每個角、每條邊各自）在照片上量每個深度還混著多少背景色
# （alpha，這一區 BLEED_Q 的位置做得到的值），背景能假裝出來的白最多是 alpha ×（純背景比邊框白多少），門檻至少是它的 TEX_K 倍；
# 門檻低於整片白紙一半的深度起（inner_from_mm）到 STRIP_MM，直接和邊框色比「往白色偏多少」。淺色有花紋的桌面上，最外圈的判法
# （扣掉混色、門檻至少是整片背景花紋的 TEX_K 倍）把整圈都擋掉；內帶補回 0.15–0.4 mm 那一段。
# 做不到的：照片要清楚到背景在 0.2–0.3 mm 內就停住（超廣角 8 cm 那張可以）；主鏡頭 21 px/mm 那張背景滲到 0.23 mm 以上，
# 卡主確認的角大多還是找不到。比 inner_from_mm 更外面那一段照舊只有最外圈的判法：最外圈沒判到的，內帶乾淨也不能說沒有（統計分開記）。
BLEED_DE = 15.0       # 背景和邊框差 15 ΔE 以上的位置才量得出背景滲多深
BLEED_EX = 5.0        # 位置的顏色要在「邊框→背景」的混色線上：最外 STRIP_MM 裡「混不出來的白」都不到 5 ΔE（卡片自己的磨白不能算成背景）
BLEED_Q = 90          # 這一區 90% 的位置背景都不比這個多
BLEED_MIN_MM = 1.0    # 一區要有 1 mm 以上的位置可以量；不夠：這一區的內帶不判（inner_from_mm 是 None）
MIXED_SHARE = 0.6     # 內帶找到的白，超過 60% 的像素比較靠近「邊框→背景」那條線（是桌面透過來）：不是磨白
INNER_MIN_SCORE = 3.0 # 內帶多找到的一塊，分數要到 3（= RIM_SPECK_MIN_SCORE）才算：20 面真實照片裡內帶多出來、不到 3 的 4 塊
                      # （2.0–2.8）都在卡主確認不是傷的地方（背面左邊的污漬兩次、印刷的白點、評級盒裡的卡）；確認的角 9.9 和 25.5


def _thick(m, ppm):
    """一塊白邊（列 = 深度、欄 = 沿輪廓）每一個位置有多厚（mm）的中位數。"""
    return float(np.median(m.sum(0)[m.any(0)])) / ppm


# 第 23 輪：外緣上的白，程式自己量得出「不在卡片上」或「和旁邊的桌面分不開」的（settle 用；這裡只標記）。
# 2026-12-31 量了 65 次掃描（不含等成績的 7 次）外緣帶子上 136 塊白（out/build/r23/reports/build.md）：
#   outside：一路亮到往外找的盡頭（OUT_STRIP_MM），卡片裡面只剩不到 OUT_IN_MM。看過的 12 塊都是桌面、手、保護套，往內最深 0.04 mm；
#     確認是真的白最外面到 −0.27 mm（461a 背面右下角，往內 0.21）：外框往內偏 0.1 mm 也還認得出來是卡上的。
#     整塊在量到的外緣外面、但沒有亮到盡頭的不算：外框偏一點點，真的磨白也會這樣（看過三塊像真的）
#   rim_light：三樣都要：切邊外面的桌面比這塊還偏白（灰桌面配藍框就是，混一點桌面進來就會泛白）、白只在最外面 LIT_THICK_MM 以內、
#     而且不比兩邊 RIM_NEAR_MM 內的切邊亮多少（一整條切邊被照到，不是這裡特別白）：分不出來。
#     確認是真的白（461a、927c 背面 17 塊，同一張卡）有 16 塊比旁邊的切邊亮 18.3–62.9（L*；另一塊 5.8，桌面夠深，這條管不到），
#     看過確定不是磨白的那一塊（6544 背面右下角）15.7。界線只靠一張卡，所以掃光影片也看得到這塊白的時候不算（glint.shown、SWEEP_DOUBT）
#   foil：這塊比邊框自己的顏色還鮮豔。磨白露出來的是白紙，和邊框混在一起只會比較淡；更鮮豔的是閃膜的彩色反光。
#     分數 2 以上的量到鮮豔度差（a*b* 的長度）：彩色反光 2 個是 44、21，其他全部在 10 以下，確認是真的都是負的（比邊框淡）。取中間
FOIL_CHROMA = 15.0
RIM_STAND, RIM_NEAR_MM = 18.0, 4.0
OUT_IN_MM = 0.05      # 外框的誤差約這麼多


def _stand(edge, a, b, step):
    """外緣上第 a..b 格比兩邊 RIM_NEAR_MM 內的切邊亮多少（L*）。edge = 每一格切邊最亮的 L*（繞一圈接起來）。"""
    n, skip = int(round(RIM_NEAR_MM / step)), int(round(0.3 / step))
    near = np.r_[a - n:a - skip, b + 1 + skip:b + 1 + n] % len(edge)
    return float(np.percentile(edge[a:b + 1], 90) - np.median(edge[near]))


def _rim_light(m, d, white, table, ppm, chroma=0.0, stand=0.0):
    """一塊白邊（列 = 深度 d、欄 = 沿輪廓）→ {"outside": True}、{"foil": True}、{"rim_light": True} 或 {}。
    white、table = 這塊白、同一段切邊外面的桌面往白色偏多少；chroma = 這塊比邊框鮮豔多少；stand 見 _stand。"""
    dd = d[np.nonzero(m)[0]]
    if dd.min() < -OUT_STRIP_MM + 1.5 / ppm and dd.max() < OUT_IN_MM:
        return {"outside": True}
    if chroma > FOIL_CHROMA:
        return {"foil": True}
    deep = float(np.median([d[np.nonzero(c)[0]].max() for c in m.T if c.any()]))
    return {"rim_light": True} if deep < LIT_THICK_MM and table >= white and stand < RIM_STAND else {}


def _foil_spot(p, band, yy, xx):
    """單色邊框上的一塊（全解析度的列、欄）是不是閃膜的彩色反光：比旁邊 1 mm 內的邊框鮮豔 FOIL_CHROMA 以上（和外緣那一條同一個道理）。"""
    r = int(round(p["ppm"]))
    sl = np.s_[max(yy.min() - r, 0):yy.max() + r + 1, max(xx.min() - r, 0):xx.max() + r + 1]
    ch = np.hypot(p["lab"][sl][..., 1], p["lab"][sl][..., 2])
    spot = np.zeros(ch.shape, bool)
    spot[yy - sl[0].start, xx - sl[1].start] = True
    around = band[sl] & ~spot
    return bool(around.any() and ch[spot].mean() - np.median(ch[around]) > FOIL_CHROMA)


def _whiteness(lab, ref):
    """每個像素往「白色」的方向偏了多少（ΔE）：(顏色 − 邊框色) 投影到 (白 − 邊框色)。藍框、黃框、銀框都適用。"""
    to_white = np.array([100.0, 0.0, 0.0], np.float32) - ref
    to_white /= np.linalg.norm(to_white, axis=-1, keepdims=True) + 1e-6
    return ((lab - ref) * to_white).sum(-1)


def _bleed(lab, ref, bg, ex, d, g, skip):
    """每一區、最外 STRIP_MM 每個深度還混著多少背景色：alpha =（顏色 − 邊框色）投影到（背景色 − 邊框色），
    只用背景和邊框分得開、而且整段都在混色線上的位置（skip 的位置不用），取 BLEED_Q 百分位，從外往內只會變少。量不到的區是 None。"""
    rows = (d >= 0) & (d < STRIP_MM)
    u = bg - ref
    n2 = (u ** 2).sum(-1)
    alpha = ((lab[rows] - ref[None]) * u[None]).sum(-1) / np.maximum(n2, 1e-6)[None]
    ok = (n2 > BLEED_DE ** 2) & (ex[rows].max(0) < BLEED_EX) & ~skip
    out = {}
    for zone in SIDES + CORNERS:
        cols = ok & (g["zone"] == zone)
        out[zone] = (np.maximum.accumulate(np.percentile(alpha[:, cols], BLEED_Q, axis=1)[::-1])[::-1]
                     if cols.sum() * g["step"] >= BLEED_MIN_MM else None)
    return out


def _mixed_share(px, ref, bg):
    """這些像素有多少比較靠近「邊框→背景」那一段，而不是「邊框→白」那一段（Lab 距離）。"""
    def dist(a, b):
        v = b - a
        t = np.clip(((px - a) * v).sum(-1) / np.maximum((v ** 2).sum(-1), 1e-6), 0, 1)
        return np.linalg.norm(px - (a + t[:, None] * v), axis=-1)
    return float((dist(ref, bg) < dist(ref, np.array([100.0, 0.0, 0.0], np.float32))).mean())


def _spark(res, sig, d, srow, reach, plain):
    """往內 SPARK_ROWS_MM 那一帶最亮的 1%（反光顆粒、閃粉），沿邊取附近最大的。plain = 每個位置是不是量得到印刷框的邊（沿邊一格一個）。
    第 14 輪：白得過平常的門檻、一路連到切邊、在這一帶裡面就停住的一塊不算進去：那是卡邊自己的磨白，磨得比 0.6 mm 深就會伸進這一帶，把自己的門檻墊高、藏掉自己。
    只在 plain 的地方：圖案印到切邊的卡，連到切邊的白就是印刷。只靠這一條才列得出來的標 own_spark，列「分不出來」（_finish）：
    84 張公開的官方圖當成沒有傷的卡，算成確定的傷會多出 12 個假的白邊（9 張，都是銀框左邊的同一段）；20 面真的照片畫 0.8 mm 深的角和邊，160 個裡多找到 4 個。"""
    lb, _ = ndi.label((res > np.maximum(Z_WHITE * sig, DE_WHITE)) & (d >= 0)[:, None])
    own = np.setdiff1d(lb[np.argmax(d >= 0)][plain], lb[srow][-1])      # 切邊那一排有、這一帶最裡面那一排沒有（印刷會一直延伸進去）
    a = np.where(np.isin(lb, own[own > 0])[srow], 0.0, res[srow])
    return ndi.maximum_filter1d(np.percentile(a, 99, axis=0), reach, mode="wrap")


def _ring_whitening(rgb, loc, p, glare, soft=None):
    """外緣白邊。回傳 (候選 list, 每個分區的統計 dict)。soft = 反光區裡「平滑的白霧」那一部分（這裡的外緣換一套比法照樣判）。

    淺色背景另外判內帶（見 BLEED_*）。內帶做不到的：照片要清楚到背景在 0.2–0.3 mm 內就停住；主鏡頭 21 px/mm 那種照片，
    卡主確認的角大多還是找不到。最外圈和背景完全混在一起的那 0.1 mm（c886 背面右下角那種）內帶也看不到，那一區照舊算沒看清楚。"""
    ppm = p["ppm"]
    g = _ring_geometry(loc, ppm)
    lab, d = _ring_sample(rgb, loc, g, ppm)
    blk = max(2, int(round(0.5 * ppm)))
    win = int(RUN_MM / 0.5) | 1
    rows = (d >= REF_MM[0]) & (d <= REF_MM[1])
    ref = np.stack([_run_median(np.median(lab[rows, :, c], 0)[None], blk, win)[0] for c in range(3)], -1)
    w = _whiteness(lab, ref[None])
    dL = lab[..., 0] - ref[None, :, 0]
    res = w - _run_median(w, blk, win)
    sig = np.maximum(_lower_sigma(res, 4 * blk, 5), float(np.median(np.abs(res[rows])) * 1.4826))
    res_p, sig_p = res, sig                                         # 直接和邊框色比（內帶用）
    # 磨白的邊，定位的輪廓常常落在白邊的內側，所以白邊也要往輪廓外找 OUT_STRIP_MM。
    # 深色背景：模糊把背景混進來只會變暗，直接看「往白色偏多少」就可以。
    # 淺色背景：外緣那一圈是「邊框色和背景色的混合」，混合本身就比邊框白。改看「不能用邊框色和背景色混出來的白」：
    # 把顏色差減掉沿（背景色 − 邊框色）方向的部分，剩下的往白色的分量；純混色（模糊、輪廓偏一點）是 0，露出來的白紙不是。
    # 背景色剛好在邊框色往白色的那條線上（白紙、淺灰配白框）時分不開，這一段照舊不判。
    # 背景的亮洞、反光（比同一邊的背景亮很多，而且一路延伸到更外面）兩種背景都不判。
    out_rows = (d >= -RING_OUT_MM) & (d <= -0.5)
    far = lab[out_rows, :, 0].mean(0)[None]
    far_res = (far - _run_median(far, blk, win))[0]
    far_bright = ndi.binary_dilation(far_res > max(3 * np.median(np.abs(far_res)) * 1.4826, 5.0),
                                     iterations=int(round(GAP_MM * ppm)))
    light_bg = ndi.binary_dilation(_run_median(far - ref[None, :, 0], blk, 3)[0] > -DARK_BG_DL,
                                   iterations=int(round(GAP_MM * ppm)))
    bg = np.stack([_run_median(np.median(lab[out_rows, :, c], 0)[None], blk, 3)[0] for c in range(3)], -1)
    u = bg - ref
    gap = np.linalg.norm(u, axis=-1, keepdims=True)
    u = np.where(gap > BG_SAME_DE, u / (gap + 1e-6), 0.0)           # 背景和邊框幾乎同色：混色不會變白，不用扣
    tw = np.array([100.0, 0.0, 0.0], np.float32) - ref
    tw /= np.linalg.norm(tw, axis=-1, keepdims=True) + 1e-6
    t = tw - (tw * u).sum(-1, keepdims=True) * u
    sep = np.linalg.norm(t, axis=-1)                                 # 白色有多少比例不在「邊框→背景」那條線上（0–1）
    ex = ((lab - ref[None]) * (t / (sep[:, None] + 1e-6))[None]).sum(-1).astype(np.float32)
    ex_res = ex - _run_median(ex, blk, win)
    ex_sig = np.maximum(_lower_sigma(ex_res, 4 * blk, 5), float(np.median(np.abs(ex_res[rows])) * 1.4826))
    # 背景自己的花紋（木紋的亮條、桌面的亮點）也會「比混色白」：外緣那一圈最多只會混進這麼多。
    # 附近 TEX_RUN_MM 內背景自己偏白多少（第 95 百分位），門檻就至少要比它高；高到連整片白紙都過不了的地方，這一段不判
    tex = ndi.percentile_filter(np.maximum(ex[out_rows].max(0), 0), 95, size=int(round(TEX_RUN_MM * ppm)) | 1, mode="wrap")
    paper = np.linalg.norm(np.array([100.0, 0.0, 0.0], np.float32) - ref, axis=-1) * sep     # 整片白紙會量到多少
    unmix = light_bg & ~far_bright & (sep >= SEP_MIN) & (TEX_K * tex < 0.5 * paper)          # 淺色背景、但分得開：用「混不出來的白」判
    unsafe = far_bright | (light_bg & ~unmix)
    res = np.where(unmix[None, :], ex_res, res)
    sig = np.where(unmix[None, :], np.maximum(ex_sig, TEX_K * tex[None, :] / Z_WHITE), sig)
    safe_in = 2.0 * p["edge_w"] + 0.05
    strip = (((d >= 0) & (d < STRIP_MM))[:, None] & ~(unsafe[None, :] & (d < safe_in)[:, None])
             | ((d >= -OUT_STRIP_MM) & (d < 0))[:, None] & ~unsafe[None, :])
    h, wd = p["mask"].shape
    gx = np.clip(np.round((g["x"] + GLARE_COL * g["nx"] + MARGIN_MM) * ppm).astype(int), 0, wd - 1)
    gy = np.clip(np.round((g["y"] + GLARE_COL * g["ny"] + MARGIN_MM) * ppm).astype(int), 0, h - 1)
    in_glare = glare[gy, gx]
    white = strip & (res > np.maximum(Z_WHITE * sig, DE_WHITE)) & (dL > -2.0) & ~in_glare[None, :]
    srow = (d >= SPARK_ROWS_MM[0]) & (d <= SPARK_ROWS_MM[1])
    plain = np.isin(g["zone"], p["plain_zones"])
    reach = int(round(SPARK_ALONG_MM * ppm)) | 1
    # 外緣的白要比「同一段、往內 0.6–1.5 mm 那一帶最亮的 1%」再白 SPARK_K 倍：反光的顆粒、閃粉到處都有，磨白只在最外圈。
    # 一般的邊框這一帶很乾淨（OLD/NEW 背面中位數 2–3 ΔE），門檻不變；NEW 背面上邊 25.6 mm 的假白邊旁邊是 30–37
    spark_n = _spark(res, sig, d, srow, reach, plain)
    own = white & (res > SPARK_K * spark_n[None, :]) & ~(res > SPARK_K * _spark(res, sig, d, srow, reach, plain & False)[None, :])   # 只靠第 14 輪那一條才過的
    white &= res > SPARK_K * spark_n[None, :]
    # 每個位置：亮點門檻有沒有比平常的門檻高（每一區的比例寫進 stats 的 spark_raised_fraction）。到處都有效：滿版閃卡、印刷的邊框上
    # 靈敏度被拉低時看得出來。實測（out/build/wf5/fix/spark_rule.txt）拿掉這一條：卡主確認的磨白一個都沒多也沒少，
    # 多出來的是已知假的 NEW 背面上邊 25.6、正面上邊 48.7、back_landscape 右邊 51.1（反光那一片），和一些真假不知道的弱點
    srows = (d >= 0) & (d < STRIP_MM)
    spark_up = SPARK_K * spark_n > np.median(np.maximum(Z_WHITE * sig[srows], DE_WHITE), 0)
    veil = in_glare & (soft[gy, gx] if soft is not None else False)
    if veil.any():
        vwin = int(round(VEIL_RUN_MM / 0.5)) | 1
        base = np.where(unmix[None, :], ex, w)
        rv = base - _run_median(base, blk, vwin)
        sv = np.maximum(_lower_sigma(rv, 4 * blk, 5), float(np.median(np.abs(rv[rows])) * 1.4826))
        spark = _spark(rv, sv, d, srow, reach, plain)
        head = np.where(unmix, paper, np.linalg.norm(np.array([100.0, 0.0, 0.0], np.float32) - ref, axis=-1))
        head = head - _run_median(np.median(w[rows], 0)[None], blk, vwin)[0]           # 白霧已經用掉的「往白色」的量
        veil &= SPARK_K * spark < VEIL_HEADROOM * head
        thr = np.maximum(np.maximum(Z_WHITE * sv, DE_WHITE), SPARK_K * spark[None, :])
        white |= strip & (rv > thr) & (dL > -2.0) & veil[None, :]
        own = np.where(veil[None, :], strip & (rv > thr) & ~(rv > SPARK_K * _spark(rv, sv, d, srow, reach, plain & False)[None, :]), own)
        res = np.where(veil[None, :], rv, res)
        sig = np.where(veil[None, :], np.maximum(sv, thr / Z_WHITE), sig)
    # 內帶（第 7d 輪，見 BLEED_*）：白霧裡照舊用上面那套。顆粒反光、閃膜的遮罩在角上不擋內帶（卡片自己的磨白會讓那一塊看起來有顆粒）
    is_corner = np.isin(g["zone"], CORNERS)
    prof = _bleed(lab, ref, bg, ex, d, g, veil | (in_glare & ~is_corner))
    a = np.full((len(d), len(veil)), np.nan, np.float32)
    for zone, v in prof.items():
        if v is not None:
            a[np.ix_(srows, g["zone"] == zone)] = v[:, None]
    bw = np.maximum(((bg - ref) * tw).sum(-1), 0)                   # 純背景比邊框往白色多多少（深色背景是 0）
    floor = np.where(np.isnan(a), np.inf, TEX_K * a * bw[None, :])  # 背景最多假裝出來的白 × TEX_K
    inner = (floor < 0.5 * np.linalg.norm(np.array([100.0, 0.0, 0.0], np.float32) - ref, axis=-1)[None, :])
    inner &= (light_bg & ~veil & ~(in_glare & ~is_corner))[None, :]   # 深色背景：最外圈本來就直接和邊框比，不用內帶
    spark_p = _spark(res_p, sig_p, d, srow, reach, plain)
    thr_p = np.maximum(np.maximum(np.maximum(Z_WHITE * sig_p, DE_WHITE), SPARK_K * spark_p[None, :]), floor)
    new = inner & (res_p > thr_p) & (dL > -2.0) & ~white
    own |= new & ~(res_p > SPARK_K * _spark(res_p, sig_p, d, srow, reach, plain & False)[None, :])
    k = int(round(GAP_MM * ppm)) | 1
    close = lambda x: cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
    res_s, sig_s = np.where(new, res_p, res), np.where(new, sig_p, sig)
    lb, n = ndi.label(close(white | new))
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        m = (lb[sl] == j) & new[sl]
        if not m.any():
            continue
        cc = np.nonzero(m)[1]
        mw = (lb[sl] == j) & (white[sl] | new[sl])
        score = float((res_s[sl][mw] / sig_s[sl][mw]).mean()) * np.sqrt(mw.sum() / ppm ** 2)   # 和 _candidate 的 anomaly_strength 同一個算法
        dd = d[sl[0]][np.nonzero(m)[0]]
        lit = g["zone"][sl[1].start + cc[len(cc) // 2]] not in CORNERS and _thick(m, ppm) < LIT_THICK_MM
        if (score < INNER_MIN_SCORE or dd.max() - dd.min() < LIT_EDGE_SPAN_MM or lit
                or _mixed_share(lab[sl][m], ref[sl[1]][cc], bg[sl[1]][cc]) > MIXED_SHARE):
            new[sl] &= ~m                                             # 太弱、切邊被照到的亮線，或顏色在混色線上（桌面透過來）：內帶這一塊不算
    white = white | new
    # 這張照片在每個位置看得到多淡的磨白（第 7 輪，E2）：要被判成白邊，最外圈至少要比同一邊白這麼多（ΔE，「往白色偏多少」的單位）。
    # 門檻 = 平常的門檻（Z_WHITE 個標準差、DE_WHITE）和亮點門檻取大的；用「混不出來的白」判的地方，量到的只有白色裡 sep 那一份，換回同一個單位
    thr_col = np.median(np.maximum(Z_WHITE * sig[srows], DE_WHITE), 0)
    thr_col = np.where(veil, thr_col, np.maximum(thr_col, SPARK_K * spark_n))
    need = thr_col / np.where(unmix, np.maximum(sep, 1e-3), 1.0)
    lb, n = ndi.label(close(white))
    cands, keep, found, marks, whites = [], np.zeros_like(white), np.zeros_like(white), [], []
    edge_L = lab[(d >= -0.3) & (d <= 0.2), :, 0].max(0)
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        m = (lb[sl] == j) & white[sl]
        area = m.sum() / ppm ** 2
        if area < MIN_WHITE_MM2:
            continue
        keep[sl] |= m
        cols = np.arange(sl[1].start, sl[1].stop)
        mid = cols[len(cols) // 2]
        zone = g["zone"][mid]
        rr, cc = np.nonzero(m)
        xs = g["x"][cols[cc]] + d[sl[0]][rr] * g["nx"][cols[cc]]
        ys = g["y"][cols[cc]] + d[sl[0]][rr] * g["ny"][cols[cc]]
        z = float((res_s[sl][m] / sig_s[sl][m]).mean())
        cands.append(_candidate("corner" if zone in CORNERS else "edge", zone, "whitening", xs, ys, area,
                                contrast=float(res_s[sl][m].mean()), z=z,
                                size=len(np.unique(cc)) * g["step"], width=float(d[sl[0]][rr].max() + 1 / ppm)))
        cands[-1]["shape_mm"] = [round(v, 3) for v in _shape(xs, ys)]          # (長, 寬)：主軸方向的 4 倍標準差
        cands[-1]["depth_mm"] = [round(float(d[sl[0]][rr].min()), 3), round(float(d[sl[0]][rr].max()), 3)]   # 離外緣多深（負 = 卡外）
        if (float(d[sl[0]][rr].max() - d[sl[0]][rr].min()) < LIT_EDGE_SPAN_MM
                or zone not in CORNERS and _thick(m, ppm) < LIT_THICK_MM):
            cands[-1]["lit_edge"] = True                    # 只有一兩個像素厚的亮線、或直邊上一路細細的一條：切邊被光照到
        cands[-1].update(_rim_light(m, d[sl[0]], float(w[sl][m].mean()), float(w[np.ix_(out_rows, cols[np.unique(cc)])].mean()), ppm,
                                    float(np.linalg.norm(lab[sl][m][:, 1:], axis=1).mean() - np.linalg.norm(ref[sl[1]][cc][:, 1:], axis=1).mean()),
                                    _stand(edge_L, cols[cc.min()], cols[cc.max()], g["step"])))
        # 沒有第 14 輪那一條時還剩下的，一塊一塊看：每一塊都太小、或只是一條亮線，就是只靠那一條才列得出來
        # （這一塊自己也只是一條亮線的：以前就會看到同一條、一樣沒有判，標記和說明照舊。第 14b 輪 G-5）
        old = m & ~own[sl]
        lo, no = ndi.label(close(old))
        for q in ((lo == i) & old for i in range(1, no + 1)):
            dd = d[sl[0]][np.nonzero(q)[0]]
            if q.sum() / ppm ** 2 >= MIN_WHITE_MM2 and (cands[-1].get("lit_edge") or dd.max() - dd.min() >= LIT_EDGE_SPAN_MM and (zone in CORNERS or _thick(q, ppm) >= LIT_THICK_MM)):
                break
        else:
            cands[-1]["own_spark"] = True
        if veil[cols[cc]].any():
            cands[-1]["in_veil"] = True                     # 在白霧反光裡判的（不當成反光區裡的候選）
        if new[sl][m].any():
            cands[-1]["inner"] = True                       # 內帶判到的（顆粒反光的遮罩不擋內帶）
            if not cands[-1].get("lit_edge"):
                found[sl] |= m
        whites.append((cands[-1], np.unique(cols[cc])))
        if zone in CORNERS:
            marks.append((cands[-1], np.zeros_like(white)))
            marks[-1][1][sl] = m
    p["ring_strip"] = (dict(g, d=d, lab=lab, ref=ref, white=white), marks, whites)   # detect 的 strip（掃光對質用，不進結果）
    for c in cands:                                         # 外緣上一個孤立的小圓點：灰塵或小缺口，單張照片分不出來
        L, W = c["shape_mm"]
        alone = not any(o is not c and _overlap(c, o, RIM_SPECK_GAP_MM) for o in cands)
        if L < RIM_SPECK_LEN_MM and L < RIM_SPECK_RATIO * W and alone:
            c["rim_speck"] = True                           # 分數算好以後（_finish）才決定要不要改列「分不出來」
    stats = {}
    nbin = max(1, int(round(BIN_MM * ppm)))
    zone_in = np.isin(g["zone"], np.unique(g["zone"][found.any(0)]))
    seen_in = inner.any(0) & zone_in                                # 內帶找到白邊的區：內帶判過的位置算有判（反光遮罩擋不住它）
    p["ring_veil"] = (g, veil | seen_in)                            # 外緣判過了的位置（白霧裡、內帶）
    for zone in SIDES + CORNERS:
        cols = g["zone"] == zone
        col_white = keep[:, cols].sum(0) >= 2                         # 這個位置有沒有白邊（至少 2 個像素深）
        bins = col_white[:len(col_white) // nbin * nbin].reshape(-1, nbin).any(1)
        depth_px = keep[:, cols].sum(0)
        judged = float(1 - (in_glare & ~veil & ~seen_in)[cols].mean())
        seen = cols & ~(in_glare & ~veil) & ~unsafe
        icol = cols & inner.any(0)
        first = d[np.argmax(inner[:, icol], 0)]
        stats[zone] = {"need_de": float(np.median(need[seen])) if seen.any() else None,   # 這裡看得到的磨白最淡要多白（見上面）
                       "length_mm": float(cols.sum() * g["step"]),          # 這個分區的輪廓長度
                       "whitened_mm": float(bins.sum() * BIN_MM),           # 有白邊的長度
                       "whitened_fraction": float(bins.mean()),             # 佔這個分區的比例 0–1
                       "area_mm2": float(keep[:, cols].sum() / ppm ** 2),
                       "max_depth_mm": float(depth_px.max() / ppm),
                       "mean_excess": float(res_s[:, cols][keep[:, cols]].mean()) if keep[:, cols].any() else 0.0,
                       "judged_fraction": judged,                           # 沒被反光擋住、真的有判的比例（白霧裡換一套比法判的也算）
                       "veil_fraction": float(veil[cols].mean()),           # 其中在白霧反光裡判的比例
                       "spark_raised_fraction": float(spark_up[cols].mean()),   # 亮點門檻比平常高的比例（這一段的靈敏度被拉低多少）
                       "outer_unjudged_fraction": float(unsafe[cols].mean()),  # 背景太亮、最外面那一圈沒辦法判的比例
                       "inner_from_mm": float(np.median(first)) if icol.any() else None,   # 內帶從多深開始判（中位數；None = 內帶沒判）
                       "inner_judged_fraction": float(icol[cols].mean()),   # 內帶有判的比例（白霧裡的不算，那裡照舊用白霧的比法）
                       "need_de_inner": float(np.median([np.median(thr_p[inner[:, j], j]) for j in np.nonzero(icol)[0]]))
                                        if icol.any() else None}            # 內帶看得到的磨白最淡要多白
    return cands, stats


def _candidate(zone, where, kind, xs, ys, area, contrast, z, size, width):
    """共用的候選格式。xs, ys = 這個候選所有像素的卡片座標 mm。"""
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    return {"x_mm": (x0 + x1) / 2, "y_mm": (y0 + y1) / 2,              # 外框中心
            "w_mm": max(x1 - x0, 0.05), "h_mm": max(y1 - y0, 0.05),
            "zone": zone, "where": where, "kind": kind, "area_mm2": float(area),
            "size_mm": float(size), "width_mm": float(width), "contrast": float(contrast),
            "anomaly_strength": float(abs(z) * np.sqrt(area)),            # 平均偏離（幾個雜訊標準差）× sqrt(面積 mm²)
            "print_expected": 0.0, "glare": False, "source": "photo"}


# ---------------------------------------------------------------- 和周圍比：細尺度的殘差、雜訊、反光區

MED_MM = 0.6          # 「周圍」= 0.6 mm 見方的中位數：比它小的點、比它細的線會留在殘差裡，大塊印刷的邊界不會
BLOCK_MM = 0.5        # 雜訊用 0.5 mm 的小塊估
GLARE_MIN_MM2 = 4.0   # 邊框上的白霧至少 4 mm²
GLARE_RATIO = 2.5     # 第 7e 輪以前的遮罩：小塊的紋理比同亮度最平滑的地方粗 2.5 倍以上（只留給背面模型的門檻，見 _texture_mask）


def _block_stat(a, b, q):
    """每 b×b 像素一塊，取第 q 分位數（0–1）。"""
    hb, wb = a.shape[0] // b, a.shape[1] // b
    x = a[:hb * b, :wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, b * b)
    k = int(q * (b * b - 1))
    return np.partition(x, k, axis=2)[..., k]


def _residual(p):
    """r = 亮度 − 周圍的中位數（L*）；sigma = 附近最平的地方的雜訊（L*）；rough = 紋理比同亮度該有的雜訊粗幾倍。"""
    ppm, L = p["ppm"], p["L"]
    u8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    k = int(round(MED_MM * ppm)) | 1
    r = (u8.astype(np.float32) - cv2.medianBlur(u8, k)) / 2.55
    b = max(4, int(round(BLOCK_MM * ppm)))
    m50 = _block_stat(np.abs(r), b, 0.5) * 1.4826
    floor = cv2.GaussianBlur(cv2.erode(m50, np.ones((5, 5), np.uint8)), (0, 0), 1.5)
    hb, wb = floor.shape
    size = (wb * b, hb * b)
    inside = cv2.resize(p["depth"][:hb * b, :wb * b], (wb, hb), interpolation=cv2.INTER_AREA) > 0.5
    Lb = cv2.resize(L[:hb * b, :wb * b], (wb, hb), interpolation=cv2.INTER_AREA)
    cen, val = [], []
    for a in range(0, 100, 10):                              # 感光元件的雜訊和亮度有關：每 10 個 L* 一組，取最平滑的 10%
        s = inside & (Lb >= a) & (Lb < a + 10)
        if s.sum() >= 50:
            cen.append(a + 5.0)
            val.append(np.percentile(floor[s], 10))
    rough = floor / np.maximum(np.interp(Lb, cen, val), 0.2) if cen else np.ones_like(floor)
    full = lambda x, inter: cv2.copyMakeBorder(cv2.resize(x, size, interpolation=inter), 0, L.shape[0] - size[1],
                                               0, L.shape[1] - size[0], cv2.BORDER_REPLICATE)
    p.update(r=r, sigma=np.maximum(full(floor, cv2.INTER_LINEAR), 0.5), rough_b=rough, inside_b=inside, block=b,
             rough=full(rough.astype(np.float32), cv2.INTER_LINEAR))


CLIP_LEVEL = 0.98     # 三個色版都到 0.98 以上 = 感光元件存滿（過曝），這個像素沒有資訊（只有一個色版滿的是很飽和的印刷色，不是反光）
SEEN_MIN_MM2 = 0.36   # 判不了的區域至少一個「周圍」窗（MED_MM 見方 = 0.36 mm²）：比它小的，細尺度本來就拿周圍來比
WHITE_CHROMA = 10.0   # 估紙白只用彩度 10 以下、沒有任何色版存滿的像素
STOCK_WHITE_L = 95.0  # 紙白最多當成 95 L*、最少 80 L*（見 _paper_white）。實測 20 面（out/build/wf7e/mask/white.txt）：
WHITE_MIN_L = 80.0    # 幾乎沒有存滿的照片（任一色版存滿 < 0.5%）最高 95.1（461a 正面），有反光的照片 95.8–97.4（光暈）；最低 81.8（83d2 正面，糊、暗）。
                      # 卡上沒有白色印刷時（低彩度最亮的是灰色），估出來的是灰色不是紙，所以用下限擋住


def _paper_white(p):
    """這張照片裡「露出來的白紙」有多亮（L*）。

    不能直接取整張卡最亮的 0.5%：有過曝反光的照片，最亮的地方是反光的光暈（第 7e 輪 20 面：任一色版存滿 5% 以上的照片量到
    97.7–99.5 L*，其他 83.9–97.6），紙白被高估，遮罩就會在反光最多的照片縮小。改成只用沒有存滿、彩度低的像素的第 99.5 百分位，
    夾在 WHITE_MIN_L 和 STOCK_WHITE_L 之間。"""
    img, lab = p["img"], p["lab"]
    ok = (p["depth"] > EDGE_SAFE_MM) & (img.max(-1) < CLIP_LEVEL) & (np.hypot(lab[..., 1], lab[..., 2]) < WHITE_CHROMA)
    if ok.sum() < 1000:
        return STOCK_WHITE_L
    return float(np.clip(np.percentile(p["L"][ok], 99.5), WHITE_MIN_L, STOCK_WHITE_L))


def _texture_mask(p):
    """第 7e 輪以前的「反光／閃膜區」：小塊的紋理比同亮度最平滑的地方粗 GLARE_RATIO 倍、至少 GLARE_MIN_MM2。

    判傷已經不用它（量到的主要是印刷網點，見 _glare）。只留給背面模型的門檻（scan.MODEL_MAX_GLARE）：那個 10% 是照這個遮罩定的，
    換成新的遮罩，同一個門檻放進模型的背面就不一樣（第 7e 輪在十次掃描上重算：d880、2651 會被加進去，461a 反而被擋掉），
    沒有人量過那樣對找傷有什麼影響。照真正會污染模型的量重新定門檻，還沒做。"""
    g = cv2.morphologyEx(((p["rough_b"] > GLARE_RATIO) & p["inside_b"]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lb, _ = ndi.label(g)
    big = np.bincount(lb.ravel()) * (p["block"] / p["ppm"]) ** 2 >= GLARE_MIN_MM2
    big[0] = False
    b, (h, w) = p["block"], p["mask"].shape
    m = cv2.resize(big[lb].astype(np.uint8), (lb.shape[1] * b, lb.shape[0] * b), interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, w - m.shape[1], cv2.BORDER_REPLICATE) > 0


def _glare(p, band):
    """判不了的地方：這裡如果有一個露出白紙的點，細尺度抓不到。band = 邊框帶。回傳 (全解析度的布林遮罩, 區域 list)。

    第 7e 輪改寫。舊版用「紋理比同亮度最平滑的地方粗 2.5 倍」，實測量到的主要是解析出來的印刷網點（照片越清楚越多，
    Sylveon 背面 3%→49%），畫進去的白點在遮罩裡外看得到的比例幾乎一樣（out/build/wf7e/glare）。現在直接問細尺度：
      過曝  = MED_MM 見方裡一半以上的像素三個色版都存滿（周圍的中位數本身就是存滿的白，亮的傷殘差是 0）；
      看不到 = 紙白 − 周圍 < max(Z_HI × sigma, MIN_CONTRAST)：細尺度要一個點比周圍亮 Z_HI 個雜訊標準差、而且至少 MIN_CONTRAST 個 L*
              才列（sigma 就是細尺度自己用的雜訊，不另外估）；邊框帶和外緣那一圈改用「周圍的顏色離紙白的 ΔE」
              （那裡的細尺度和磨白也看彩度，黃框上的白點亮度差不多、彩度差很多）。
    每個部分的遮罩放在 p["mask_parts"]。"""
    ppm, L, img = p["ppm"], p["L"], p["img"]
    inside = p["depth"] > 0
    k = int(round(MED_MM * ppm)) | 1
    clipped = cv2.blur((img.min(-1) >= CLIP_LEVEL).astype(np.float32), (k, k)) >= 0.5
    white = _paper_white(p)
    bg = np.clip(L * 2.55, 0, 255).astype(np.uint8).astype(np.float32) / 2.55 - p["r"]   # 周圍的中位數（_residual 已經算過）
    head = np.maximum(white - bg, 0)                                         # 卡面：細尺度只看亮度，白點要比周圍亮
    colour = band | (p["depth"] < RING_IN_MM)
    a_bg, b_bg = cv2.blur(p["lab"][..., 1], (k, k)), cv2.blur(p["lab"][..., 2], (k, k))
    head = np.where(colour, np.hypot(head, np.hypot(a_bg, b_bg)), head)
    need = np.maximum(Z_HI * p["sigma"], MIN_CONTRAST)
    blind = head < need
    parts = {"clipped": clipped, "blind": blind}
    g = np.zeros(L.shape, bool)
    for v in parts.values():
        g |= v
    g = cv2.morphologyEx((g & inside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))   # 比一個「周圍」窗還細的（印刷的邊界）不算
    lb, n = ndi.label(g)
    zones = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        m = lb[sl] == j
        area = float(m.sum()) / ppm ** 2
        if area < SEEN_MIN_MM2:
            lb[sl][m] = 0
            continue
        x0, x1 = sl[1].start / ppm - MARGIN_MM, sl[1].stop / ppm - MARGIN_MM
        y0, y1 = sl[0].start / ppm - MARGIN_MM, sl[0].stop / ppm - MARGIN_MM
        cf = float(clipped[sl][m].mean())
        hd, nd = float(np.median(head[sl][m])), float(np.median(need[sl][m]))
        zones.append({"kind": "glare", "text": ("過曝：照片在這裡是全白，看不到傷" if cf >= 0.5 else
                                                "太亮：露出白紙的傷在這裡和周圍差不夠多，看不出來" if hd < MIN_CONTRAST or nd <= MIN_CONTRAST else
                                                "紋理太粗（印刷網點、閃膜顆粒）：露出白紙的小點在這裡和紋理分不開"),
                      "x_mm": (x0 + x1) / 2, "y_mm": (y0 + y1) / 2, "w_mm": x1 - x0, "h_mm": y1 - y0, "area_mm2": area,
                      "clipped_fraction": cf, "need_L": nd, "headroom_dE": hd})
    mask = lb > 0
    p["mask_parts"] = {k_: v & mask for k_, v in parts.items()}
    p["white_L"], p["head"], p["need"] = white, head, need
    zones.sort(key=lambda z: -z["area_mm2"])
    return mask, zones


# ---------------------------------------------------------------- 2. 邊框：外緣到印刷框之間的單色帶

FRAME_DE = 12.0       # 和邊框色差超過 12 = 離開邊框（和 centering 的 15 同一個量級，取小一點讓邊框帶保守）
EDGE_SAFE_MM = 0.3    # 邊框帶離外緣至少 0.3 mm（更外面歸「外緣」那一圈管）
FRAME_SAFE_MM = 0.3   # 離印刷框至少 0.3 mm（印刷框的模糊 + 定位誤差，不讓圖案漏進來）
MAX_BORDER_MM = 9.0
MIN_BORDER_MM = 1.5   # 邊框比 1.5 mm 窄：扣掉兩邊的安全距離後剩不到 1 mm，不當成邊框帶
FRAME_STEP_MM = 0.3   # 色差要在 0.3 mm 內升上去才算印刷框
FRAME_TOL_MM = 0.15   # 印刷框位置落在擬合線 ±0.15 mm 內才算同一條線（定位和模糊的誤差約 0.1 mm）
FRAME_MIN_FRAC = 0.4  # 至少 40% 的位置落在線上才算找到印刷框（其餘可以被反光、同色圖案蓋掉）
MAX_FRAME_SLOPE = 0.03  # 印刷框相對外緣最多歪 0.03 mm/mm（1.7 度）


def _frame(p, loc):
    """每邊的邊框寬度（外緣到印刷框）：寬度 = a + b·沿邊位置。找不到清楚的印刷框（滿版卡）是 None。"""
    ppm, out = p["ppm"], {}
    t = np.arange(0, MAX_BORDER_MM, 1.0 / ppm)
    for side in SIDES:
        length = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
        s = np.arange(6.0, length - 6.0, 0.5)
        off = card.edge_offset(loc, side, s)[:, None]
        S, T = np.broadcast_to(s[:, None], (len(s), len(t))), t[None, :]
        x, y = {"top": (S, T - off), "bottom": (S, CARD_H_MM + off - T),
                "left": (T - off, S), "right": (CARD_W_MM + off - T, S)}[side]
        lab = cv2.remap(p["lab"], ((x + MARGIN_MM) * ppm).astype(np.float32), ((y + MARGIN_MM) * ppm).astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ref = ndi.median_filter(np.median(lab[:, (t >= REF_MM[0]) & (t <= REF_MM[1])], 1), size=(9, 1), mode="nearest")
        de = ndi.gaussian_filter1d(np.linalg.norm(lab - ref[:, None], axis=2), 2.0, axis=0)
        k = max(1, int(round(FRAME_STEP_MM * ppm)))
        step = np.zeros(de.shape, bool)                      # 印刷框是一個清楚的階梯；反光、陰影是慢慢變的
        step[:, :-k] = (de[:, k:] > FRAME_DE) & (de[:, k:] - de[:, :-k] > FRAME_DE / 2)
        step[:, t < REF_MM[1]] = False
        width = np.where(step.any(1), t[step.argmax(1)] + FRAME_STEP_MM / 2, np.nan)
        # 圖案裡和邊框同色的區塊只會讓「第一個階梯」變深，不會變淺：所以取偏淺的那一群（第 30 百分位）當印刷框，
        # 寧可把邊框帶估窄，也不要把圖案算進來。斜率在 ±MAX_FRAME_SLOPE 裡試 13 個，取落在 ±FRAME_TOL_MM 內最多的
        best = (0, 0.0, 0.0)
        if np.isfinite(width).sum() >= FRAME_MIN_FRAC * len(s):
            for slope in np.linspace(-MAX_FRAME_SLOPE, MAX_FRAME_SLOPE, 13):
                a0 = np.nanpercentile(width - slope * s, 30)
                n_in = int((np.abs(width - slope * s - a0) < FRAME_TOL_MM).sum())
                if n_in > best[0]:
                    best = (n_in, a0, slope)
        fit = np.array([best[2], best[1]])
        inl = np.abs(width - np.polyval(fit, s)) < FRAME_TOL_MM
        if inl.sum() >= 10:                                 # 選出來的那一群再做一次最小平方（斜率更準）
            fine = np.polyfit(s[inl], width[inl], 1)
            fit = fine if abs(fine[0]) <= MAX_FRAME_SLOPE else fit
        good = best[0] >= FRAME_MIN_FRAC * len(s) and np.polyval(fit, length / 2) >= MIN_BORDER_MM
        out[side] = (float(fit[1]), float(fit[0])) if good else None
    return out


def _full_art(p, loc, frame):
    """滿版卡：找到的印刷框加上「被反光擋住的有框邊」不到 MIN_FRAME_SIDES 條。

    被反光擋住的邊 = 沒找到印刷框，但最外圈（REF_MM 深）有 GLARE_SIDE_FRAC 以上是找到的那幾條邊的邊框色，或邊框色上蓋了白霧。
    一條都沒找到時沒有邊框色可比：照舊是滿版卡。"""
    found = [s for s in SIDES if frame[s] is not None]
    if len(found) >= MIN_FRAME_SIDES:
        return False
    if not found:
        return True
    ppm = p["ppm"]
    t = np.arange(REF_MM[0], REF_MM[1], 1.0 / ppm)
    strip = {}
    for side in SIDES:
        length = CARD_W_MM if side in ("top", "bottom") else CARD_H_MM
        s = np.arange(6.0, length - 6.0, 0.5)
        off = card.edge_offset(loc, side, s)[:, None]
        S, T = np.broadcast_to(s[:, None], (len(s), len(t))), t[None, :]
        x, y = {"top": (S, T - off), "bottom": (S, CARD_H_MM + off - T),
                "left": (T - off, S), "right": (CARD_W_MM + off - T, S)}[side]
        lab = cv2.remap(p["lab"], ((x + MARGIN_MM) * ppm).astype(np.float32), ((y + MARGIN_MM) * ppm).astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        strip[side] = np.median(lab, 1)
    ref = np.median(np.concatenate([strip[s] for s in found]), 0)
    chroma = lambda a: np.hypot(a[..., 1], a[..., 2])
    white = np.array([100.0, 0.0, 0.0], np.float32)
    n = len(found)
    for side in SIDES:
        if side in found:
            continue
        v = strip[side]
        border = np.linalg.norm(v - ref, axis=1) < FRAME_DE
        veil = (v[:, 0] >= ref[0] + VEIL_DL) & (chroma(v) <= chroma(ref) + VEIL_DC)
        k = np.clip((v - ref) @ (white - ref) / float((white - ref) @ (white - ref)), 0, 1)   # 白霧 = 邊框色往白色混：
        on_line = np.linalg.norm(v - (ref + k[:, None] * (white - ref)), axis=1) < FRAME_DE    # 要落在「邊框色→白」那條線附近
        n += float((border | (veil & on_line)).mean()) >= GLARE_SIDE_FRAC
    return n < MIN_FRAME_SIDES


def _band_mask(p, loc, frame):
    """邊框帶的遮罩：只用量到的外緣和印刷框（各往內縮安全距離）決定，不看顏色。回傳 (邊框帶, 印刷框邊界附近的一圈)。"""
    x, y = p["x"][None, :], p["y"][:, None]
    dist = {"left": x + card.edge_offset(loc, "left", y), "right": CARD_W_MM + card.edge_offset(loc, "right", y) - x,
            "top": y + card.edge_offset(loc, "top", x), "bottom": CARD_H_MM + card.edge_offset(loc, "bottom", x) - y}
    pos = {"left": y, "right": y, "top": x, "bottom": x}
    band = np.zeros(p["mask"].shape, bool)
    wide = np.zeros(p["mask"].shape, bool)
    for side in SIDES:
        if frame[side] is not None:
            a, b = frame[side]
            band |= dist[side] < a + b * pos[side] - FRAME_SAFE_MM
            wide |= dist[side] < a + b * pos[side] + 1.5 * FRAME_SAFE_MM
    safe = max(EDGE_SAFE_MM, 2.0 * p["edge_w"])              # 照片模糊時，背景的顏色會滲進來更深
    band &= p["depth"] >= safe
    p["side"] = np.argmin(np.stack(np.broadcast_arrays(dist["top"], dist["right"], dist["bottom"], dist["left"])), 0).astype(np.uint8)
    return band, wide & ~band & (p["depth"] >= safe)


VEIL_DL = 6.0         # 邊框上的反光：比整圈邊框的中位數亮 6 個 L* 以上……
VEIL_DC = -5.0        # ……而且彩度低 5 以上（光線比較亮只會讓彩度跟著變高；反光是加上白光，彩度會掉）


def _band_glare(p, band):
    """邊框帶上的反光（一片平滑的白霧，不一定有顆粒）。回傳 (全解析度遮罩, 區域 list)。"""
    ppm = p["ppm"]
    h, w = band.shape
    size = (int(round(w * COARSE_PPM / ppm)), int(round(h * COARSE_PPM / ppm)))
    wt = cv2.resize(band.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    ok = wt > 0.5
    if ok.sum() < 200:
        return np.zeros(band.shape, bool), []
    chroma = np.hypot(p["lab"][..., 1], p["lab"][..., 2])
    Lc = cv2.GaussianBlur(cv2.resize(p["L"] * band, size, interpolation=cv2.INTER_AREA), (0, 0), 5) / np.maximum(cv2.GaussianBlur(wt, (0, 0), 5), 1e-3)
    Cc = cv2.GaussianBlur(cv2.resize(chroma * band, size, interpolation=cv2.INTER_AREA), (0, 0), 5) / np.maximum(cv2.GaussianBlur(wt, (0, 0), 5), 1e-3)
    veil = ok & (Lc - np.median(Lc[ok]) > VEIL_DL) & (Cc - np.median(Cc[ok]) < VEIL_DC)
    lb, n = ndi.label(veil)
    zones = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        area = float((lb[sl] == j).sum()) / COARSE_PPM ** 2
        if area < GLARE_MIN_MM2:
            lb[sl][lb[sl] == j] = 0
            continue
        x0, x1 = sl[1].start / COARSE_PPM - MARGIN_MM, sl[1].stop / COARSE_PPM - MARGIN_MM
        y0, y1 = sl[0].start / COARSE_PPM - MARGIN_MM, sl[0].stop / COARSE_PPM - MARGIN_MM
        zones.append({"kind": "glare", "text": "邊框反光，這裡判不了", "x_mm": (x0 + x1) / 2, "y_mm": (y0 + y1) / 2,
                      "w_mm": x1 - x0, "h_mm": y1 - y0, "area_mm2": area,
                      "dL": float((Lc[sl][lb[sl] == j]).mean() - np.median(Lc[ok])),
                      "dC": float((Cc[sl][lb[sl] == j]).mean() - np.median(Cc[ok]))})
    grown = cv2.dilate((lb > 0).astype(np.uint8), np.ones((21, 21), np.uint8))       # 往外多留 1 mm：反光的邊緣是漸層
    return cv2.resize(grown, (w, h), interpolation=cv2.INTER_NEAREST) > 0, zones


FOIL_SEG_MM = 2.0     # 邊框沿著邊每 2 mm 一段
FOIL_HOT = 0.02       # 一邊的邊框（扣掉判不了的地方和白霧）每 2 mm 一段、偏離超過 Z_HI 的像素比例，中位數超過 2%：這一邊是閃膜或整片反光顆粒。
                      # 第 7e 輪 20 面真實照片 + pikachu 正面（out/build/wf7e/mask/foil.txt）：一般的單色邊框最高 1.65%（照片越清楚越高：
                      # c886 背面上邊 1.65%、9be7 正面左邊 1.44%、9be7 背面上邊 1.36%、Umbreon 背面右邊 1.05%，舊值 1% 會把它們當成閃膜，
                      # c886 背面上邊的指甲壓痕因此被擋住）；閃膜邊框：pikachu 正面的銀框 2.46%、3.22%，Mimikyu、Umbreon 正面 5.4–46.6%。
                      # 2% ≈ √(1.65 × 2.46)，兩群中間；離一般邊框最高值只有 0.35 個百分點


def _texture_bound(p, c):
    """白霧裡的候選，這一塊（外框外加 0.5 mm）看不出白點的原因是不是紋理太粗：紙白和周圍差得夠多（MIN_CONTRAST 以上），
    只是細尺度要的差距（Z_HI 個雜訊標準差）更大 —— 和 _glare 的區域寫「紋理太粗」同一個判法（中位數）。
    太亮（差不夠多）的反光換個角度會變，紋理不會。"""
    ppm, h, w = p["ppm"], p["head"].shape[0], p["head"].shape[1]
    px = lambda v: int(np.clip(round((v + MARGIN_MM) * ppm), 0, max(h, w)))
    sl = (slice(min(px(c["y_mm"] - c["h_mm"] / 2 - 0.5), h - 1), min(px(c["y_mm"] + c["h_mm"] / 2 + 0.5), h - 1) + 1),
          slice(min(px(c["x_mm"] - c["w_mm"] / 2 - 0.5), w - 1), min(px(c["x_mm"] + c["w_mm"] / 2 + 0.5), w - 1) + 1))
    hd, nd = float(np.median(p["head"][sl])), float(np.median(p["need"][sl]))
    return hd >= MIN_CONTRAST and hd < nd


def _band_foil(p, band, glare):
    """閃膜邊框：整條邊都是亮點，單張照片分不出哪個是傷。回傳 (遮罩, 區域 list)。"""
    hot = np.abs(p["r"]) > Z_HI * p["sigma"]
    mask, zones = np.zeros(band.shape, bool), []
    for i, side in enumerate(SIDES):
        m = band & (p["side"] == i)
        ok = m & ~glare
        along = p["x"][None, :] if side in ("top", "bottom") else p["y"][:, None]
        seg = np.broadcast_to((along / FOIL_SEG_MM).astype(int) + 1, m.shape)[ok]
        n_seg = np.bincount(seg, minlength=2)
        frac = np.bincount(seg, weights=hot[ok], minlength=2)[n_seg > 50] / n_seg[n_seg > 50]
        # 用每一段的中位數：整條邊都是亮點才算閃膜；一兩道刮痕、幾個白點只會讓少數幾段變高
        p.setdefault("foil_hot", {})[side] = float(np.median(frac)) if len(frac) >= 5 else None
        if len(frac) >= 5 and np.median(frac) > FOIL_HOT:
            mask |= m
            yy, xx = np.nonzero(m)
            x0, x1 = p["x"][xx.min()], p["x"][xx.max()]
            y0, y1 = p["y"][yy.min()], p["y"][yy.max()]
            zones.append({"kind": "glare", "text": "%s框是閃膜或佈滿反光顆粒，單張照片判不了" % _ZH[side][0],
                          "x_mm": float(x0 + x1) / 2, "y_mm": float(y0 + y1) / 2, "w_mm": float(x1 - x0),
                          "h_mm": float(y1 - y0), "area_mm2": float(m.sum()) / p["ppm"] ** 2,
                          "hot_fraction": float(np.median(frac))})
    return mask, zones


# ---------------------------------------------------------------- 細尺度的點和短線（邊框 + 卡面）

Z_LO = 4.0            # 殘差超過 4 個雜訊標準差的像素連成一塊
Z_HI = 6.0            # 一塊裡最強的像素至少 6 個標準差
MIN_BLOB_MM2 = 0.004  # 至少 0.004 mm²（約 0.07 mm 見方）
MIN_CONTRAST = 6.0    # 平均至少差 6 個 L*：pikachu_back 的雜訊小點都在 5.3 以下，真的白點在 6.6 以上
BUSY_BOX_MM = 2.0     # 「這裡本來就有印刷嗎」：看周圍 2 mm 見方裡，除了自己以外還有多少像素也是異常
BUSY_FULL = 0.03      # 周圍 3% 以上的像素都異常 = 這裡是文字或線條圖案，print_expected = 1
                      # 這個門檻很嚴：5 張真的照片的卡面有 54–92% 的面積會被當成「有印刷」（見 out/build/damage/print_expected.txt），
                      # 也就是沒有參考圖時，卡面上的候選幾乎都被壓掉——這是照「印刷要壓得夠狠」的要求定的
MAX_DETAIL = 400      # 只對分數最高的 400 塊算詳細特徵
LINE_RATIO = 3.0      # 長寬比超過 3 而且長度 ≥ 1 mm 算「線」
BIG_MM = 0.8          # 沒有參考圖時，卡面上外框超過 0.8 mm 的開始當成印刷（1.6 mm 以上 print_expected = 1）：
                      # 「TM」這種孤立的小字是 1.5–2.5 mm；白點、掉漆多半小於 0.8 mm。卡面的刮痕和印刷線條單張照片分不開
SPECK_MM = 1.2        # 圓形、小於 1.2 mm 的點：污漬或小凹點，單張照片分不出來


def _shape(xs, ys):
    """一塊像素的 (長度, 寬度) mm：主軸方向的 4 倍標準差（均勻線段全長 ≈ 3.46σ）。"""
    if len(xs) < 3:
        return 0.05, 0.05
    lam = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([xs, ys])) + 1e-8 * np.eye(2)), 1e-8))
    return float(4 * lam[1]), float(4 * lam[0])


def _with_chroma(p, band):
    """回傳 (殘差, z)。邊框上除了亮度也看彩度：黃色邊框上的白點亮度幾乎沒變，但彩度掉很多。

    彩度殘差 = −(彩度 − 周圍中位數)，正的 = 比周圍白；雜訊用每一邊邊框自己的中位數絕對偏差。哪個 z 大用哪個。
    """
    C = np.hypot(p["lab"][..., 1], p["lab"][..., 2])
    u8 = np.clip(C * 1.9, 0, 255).astype(np.uint8)
    rc = -(u8.astype(np.float32) - cv2.medianBlur(u8, int(round(MED_MM * p["ppm"])) | 1)) / 1.9
    r, z = p["r"].copy(), p["r"] / p["sigma"]
    for i in range(4):
        m = band & (p["side"] == i)
        if m.sum() < 1000:
            continue
        zc = rc[m] / max(1.4826 * float(np.median(np.abs(rc[m]))), 0.5)
        use = (np.abs(zc) > np.abs(z[m])) & (np.abs(rc[m]) >= MIN_CONTRAST)   # JPEG 的色塊雜訊只有幾個單位，不算
        z[m] = np.where(use, zc, z[m])
        r[m] = np.where(use, rc[m], r[m])
    return r, z


INK_TOL_MM = 0.15     # 官方圖的墨往外擴 0.15 mm（和 reference.PE_TOL_MM 一樣：對齊誤差 + 解析度差）；沒有官方圖時字的模糊邊也用它
INK_MIN_L = 3.0       # 官方圖這裡和周圍差 3 個 L* 以上 = 有墨（reference.PE_LO 和 PE_HI 的中間）
LETTER_MM = (0.3, 1.2)  # 一個字母多高 mm。實測版權那一行的字母中位數 0.56–0.69 mm（b678、7651 正面；最矮的筆畫 0.37）；0.3 以下全是邊框的顆粒
LETTER_GAP_MM = 1.5   # 同一行字，相鄰兩個字母隔不到 1.5 mm：詞和詞中間、斜線兩邊的空白、中間糊掉一個字母
LETTER_ROW = 0.3      # 同一行字：每個字母的中線差不到字高的 0.3 倍（大寫、小寫、往下伸的字尾），離切邊一樣遠
MIN_LETTERS = 10      # 排成一行、一樣高的筆畫至少 10 個。實測 30 面（第 19 輪，不含等成績的 14 面）：單色邊框上不是字的最多 5 個（b678 背面左邊的顆粒），
                      # 版權行 43 個（b678 正面）。取兩群中間偏低，短一點的字也認得
LETTER_SOLID = 0.85   # 字母有凹、有洞：一筆裡最重的部分（最深的 0.7 倍以上）佔它自己凸包的比例，一行的中位數在 0.85 以下才是字。實測 b678 的版權行 0.37；
                      # 畫的字（15–37 px/mm、模糊 1–2.2 px、字級 0.75 和 0.9 mm，39 行）0.36–0.88，
                      # 畫的一排圓點、短直線、粗虛線、不規則的缺口（13–37 px/mm，83 排）0.91–1.0。太糊、太小的字會認不出來，寧可照樣報
INK_OUT_MM2 = 0.05    # 一筆伸到墨外面 0.05 mm²（約 0.15 × 0.33 mm）以上就不只是墨。實測 b678、7651 正面下邊的字母對官方圖最多 0.037，沒有官方圖時 0
LINE_EVEN = (0.25, 0.7)  # 橫著劃過字的刮痕：字和字中間也是滿的。一條 SHORT_LINE_MM 長的直線上最淡的地方 ÷ 附近最深的墨：b678 清楚的版權行（15–37 px/mm）
                      # 0–0.11，同一張照片畫上去的刮痕（寬 0.10–0.20 mm、深淺三種、斜 0–6 度，54 條）0.38–0.99。字糊了空白會變深（18 px/mm 再模糊 1.0、1.6 px：
                      # 整行的中位數 0.12、0.32，最多 0.31、0.63），所以門檻 = 0.25 + 2 × 整行的中位數，最多 0.7
INK_SEEN = 0.5        # 官方圖這一邊的墨，（不到附近最深的一半的不算：官方圖的字比較糊）照片上看得到一半以上才信它，不然照沒有官方圖判。實測 b678 的版權行 0.90
                      # （再模糊、縮到 15 px/mm 0.94–1.0），畫的字 0.96–1.0（故意偏 0.15 mm 0.44–0.77），別張卡的字 + 六個點 0.28。貼錯圖時那裡的東西不是印刷
GAP_PALE = 0.5        # 字中間的空白，彩度掉一半以上才是白點：黑墨的顏色糊進空白，黃框（彩度 49）的空白最多掉 15（31%，b678 下邊 5,886 個像素），
                      # 露出來的白紙彩度不到 10（掉 80%）。亮度照舊看 MIN_CONTRAST：同樣的空白最多亮 5.2 L*
PLAIN_MM = 2.0        # 邊框本來的顏色 = 2 mm 見方的中位數：比一行字（實測 0.7 mm 高）大得多，不會被墨拉走


def _off_plain(a, ppm):
    """和邊框本來的顏色差多少（a = L* 或彩度）。"""
    u8 = np.clip(a * 1.9, 0, 255).astype(np.uint8)
    return (u8.astype(np.float32) - cv2.medianBlur(u8, int(round(PLAIN_MM * ppm)) | 1)) / 1.9


def _along(m, side):
    """邊框帶的圖轉成「橫的 = 沿著切邊」（左右兩邊轉置）；再做一次就轉回來。"""
    return np.ascontiguousarray(m.T if SIDES[side] in ("left", "right") else m)


def _even(d, ppm):
    """d = 比邊框深（或亮）多少，橫的 = 沿著切邊。每個像素：經過它、和切邊差不到 15 度、SHORT_LINE_MM 長的一條直線上最淡的地方，是附近 1 mm 最深的幾倍。"""
    n = int(round(SHORT_LINE_MM * ppm)) | 1
    out = np.zeros_like(d)
    for a in range(-15, 16, 3):
        k, v = np.zeros((n, n), np.uint8), n // 2 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        cv2.line(k, tuple(np.round(n // 2 - v).astype(int).tolist()), tuple(np.round(n // 2 + v).astype(int).tolist()), 1)
        out = np.maximum(out, cv2.morphologyEx(d, cv2.MORPH_OPEN, k[k.any(1)]))
    return out / np.maximum(cv2.dilate(d, np.ones((int(round(ppm)) | 1,) * 2, np.uint8)), MIN_CONTRAST)


def _solid(blob, d):
    """一筆最重的部分佔它自己凸包的比例：圓點、短線接近 1，字母有凹、有洞。先填滿再看 d：比「周圍」窗寬的一筆，異常像素只剩外圈。"""
    hull = lambda m: cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(cv2.findNonZero(m)), 1)
    v = d * hull(blob)
    m = (v >= 0.7 * v.max()).astype(np.uint8)
    return float(m.sum()) / float(hull(m).sum())


def _text_rows(dark, d, ppm):
    """dark = 一邊的筆畫（橫的 = 沿著切邊），d = 比邊框深（或亮）多少。一行字 = MIN_LETTERS 個以上差不多高、離切邊一樣遠、一個接一個、
    而且多半有凹有洞（LETTER_SOLID）的筆畫；回傳每一行的範圍（遮罩）。刮痕是一條；虛線、一排小缺口、一排灰塵每一粒都是實心的。"""
    _, lb, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    ids = np.nonzero((st[:, cv2.CC_STAT_HEIGHT] >= LETTER_MM[0] * ppm) & (np.arange(len(st)) > 0))[0]
    ids = ids[np.argsort(st[ids, cv2.CC_STAT_LEFT])]
    x, y, w, h = st[ids, :4].T / ppm
    box = [(slice(b, b + q), slice(a, a + p)) for a, b, p, q in st[ids, :4]]
    solid = np.array([_solid((lb[s] == j).astype(np.uint8), d[s]) for j, s in zip(ids, box)])
    mid, out, t = y + h / 2, np.zeros(dark.shape, bool), INK_TOL_MM
    for i in np.nonzero(h <= LETTER_MM[1])[0]:
        letter = (h <= LETTER_MM[1]) & (np.abs(mid - mid[i]) <= LETTER_ROW * h[i]) & (h >= 0.5 * h[i]) & (h <= 1.6 * h[i])
        row = np.nonzero(letter | (h > LETTER_MM[1]) & (y < mid[i]) & (y + h > mid[i]))[0]      # 斜著劃過這一行的刮痕（連著壓到的字母）只用來接，不算字母
        end = np.maximum.accumulate(x[row] + w[row])
        for g in np.split(row, np.nonzero(x[row][1:] - end[:-1] > LETTER_GAP_MM)[0] + 1):
            g = g[letter[g]]
            if len(g) >= MIN_LETTERS and np.median(solid[g]) < LETTER_SOLID:
                y0, y1, x0, x1 = [max(int(round(v * ppm)), 0) for v in (y[g].min() - t, (y + h)[g].max() + t, x[g].min() - t, (x + w)[g].max() + t)]
                out[y0:y1, x0:x1] = True
    return out


def _border_ink(p, band, hot, r, z, ink):
    """邊框上的印刷字：異常像素裡屬於墨的那些（遮罩）。第 19 輪：邊框不是整條都沒有印刷，英文卡的版權那一行就印在下邊的邊框上。

    ink = 對齊好的官方圖的墨（reference.print_ink：L*，正 = 比邊框亮，負 = 比邊框暗）：同一個地方有同樣明暗的墨，就是印刷。
    沒有官方圖（None）：照字的樣子認（_text_rows）。只拿掉墨的像素，不拿掉整塊：壓到字的刮痕，字外面的那一段照樣是候選。
    一筆有一段伸到墨外面（INK_OUT_MM2）的是壓到字的刮痕，整筆留著。連字和字中間都是滿的、SHORT_LINE_MM 以上的一條（_even），而官方圖沒有這麼長的墨，是橫著劃過字的刮痕，不算墨。
    字和字中間的空白也拿掉：「周圍」的中位數被旁邊的墨拉過去，空白看起來就像相反明暗的點，其實和邊框一樣。
    p["ink_area"] = 印刷字的範圍（1 = 比邊框亮的字，-1 = 比邊框暗的字，0 = 沒有字）：粗尺度（_band_marks）用它認出糊掉的字，不當成壓痕或污漬。"""
    out = np.zeros(hot.shape, bool)
    if p.get("full_art"):                                   # 滿版卡的「邊框帶」是圖案，本來就不判（detect 的 foil_art）
        return out
    foil = p.get("mask_parts", {}).get("foil", np.zeros(hot.shape, bool))       # 閃膜邊框也本來就不判：滿滿的亮點會湊成一行「字」，不在那裡找
    ppm = p["ppm"]
    k = np.ones((int(round(ppm)) | 1,) * 2, np.uint8)
    disc = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(mm * ppm)) + 1,) * 2)
    chroma = np.hypot(p["lab"][..., 1], p["lab"][..., 2])
    light = (z > 0) & (p["r"] > -2.0)                       # 和下面候選的 light 同一個分法
    for i in range(4):
        side = band & ~foil & (p["side"] == i)
        yy, xx = np.nonzero(side.any(1))[0], np.nonzero(side.any(0))[0]
        if not len(yy):
            continue
        sl = slice(yy[0], yy[-1] + 1), slice(xx[0], xx[-1] + 1)
        even = lambda a: _along(_even(_along(a, i), ppm), i)
        offL, offC = _off_plain(p["L"][sl], ppm), _off_plain(chroma[sl], ppm)
        for sign, same in ((1, light), (-1, ~light)):
            m = (hot & side & same)[sl]
            mag = np.abs(r[sl]) * m
            top = cv2.dilate(mag, k)                        # 附近 1 mm 裡最重的
            stroke = m & (mag >= 0.5 * top)                 # 筆畫：字母的模糊邊連在一起的地方不算
            d = np.maximum(sign * offL, -offC if sign > 0 else 0) * side[sl]
            there = np.zeros_like(d) if ink is None else np.where(sign * ink[sl] >= INK_MIN_L, sign * ink[sl], 0) * side[sl]
            core = (there > 0) & (there >= 0.5 * cv2.dilate(there, k))
            if ink is None or core.any() and (d[core] >= INK_MIN_L).mean() < INK_SEEN:
                there = np.zeros_like(d)
                area = _along(_text_rows(_along(stroke, i), _along(d, i), ppm), i)
            else:
                area = cv2.dilate((there > 0).astype(np.uint8), disc(INK_TOL_MM)) > 0
            if not area.any():
                continue
            full = even(d)
            blur = _along(full * area, i).max(0)[_along(area, i).any(0)]
            line = full >= min(LINE_EVEN[0] + 2 * float(np.median(blur)), LINE_EVEN[1])
            line &= cv2.dilate((even(there) >= LINE_EVEN[1]).astype(np.uint8), disc(INK_TOL_MM)) == 0
            out_of_ink = cv2.morphologyEx(((d >= MIN_CONTRAST) & ~area).astype(np.uint8), cv2.MORPH_OPEN, disc(0.1))      # 字外面 0.2 mm 以上寬的深色：壓在字上的污漬
            p["ink_area"][sl][area & ~line & (cv2.dilate(out_of_ink, disc(MED_MM)) == 0)] = sign
            nb, lb = cv2.connectedComponents(stroke.astype(np.uint8), connectivity=8)
            beyond = np.bincount(lb[~area], minlength=nb) / ppm ** 2 >= INK_OUT_MM2
            beyond[0] = False
            got = m & area & ~line & ~beyond[lb]
            if not got.any():
                continue
            gap = (hot & side & ~same)[sl] & (cv2.dilate(got.astype(np.uint8), disc(MED_MM / 2)) > 0)
            near = lambda a: _mblur(a, gap.astype(np.float32), INK_TOL_MM * ppm)[0]       # 只在空白裡平均：筆畫旁邊有手機銳化的細亮邊
            dL, dC = near(offL), -near(offC)
            pale = max(GAP_PALE * float(np.median(chroma[side])), MIN_CONTRAST)
            real = dL <= -MIN_CONTRAST if sign > 0 else (dL >= MIN_CONTRAST) | (dL > -2.0) & (dC >= pale)
            out[sl] |= got | gap & ~real
    return out


def _blobs(hot, r, z, ppm):
    """異常像素連成的塊：(個數 + 1, 標籤圖, 統計, 中心, 平均的 z, 夠不夠強、夠不夠大可以當候選)。"""
    n, lb, st, cen = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    if n <= 1:
        return n, lb, st, cen, np.zeros(0), np.zeros(0, bool)
    idx = np.arange(1, n)
    area_px = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    peak = ndi.maximum(np.abs(z), lb, idx)
    mean = ndi.sum(np.abs(z), lb, idx) / area_px
    contrast = np.abs(ndi.sum(r, lb, idx)) / area_px
    return n, lb, st, cen, mean, (peak >= Z_HI) & (area_px / ppm ** 2 >= MIN_BLOB_MM2) & (contrast >= MIN_CONTRAST)


def _fine_blobs(p, band, near_frame, expect, ink=None):
    """細尺度候選。band = 邊框帶遮罩；near_frame = 印刷框邊界附近；expect = 參考圖給的 print_expected（或 None）；ink 見 _border_ink。"""
    ppm = p["ppm"]
    r, z = _with_chroma(p, band)
    hot = (np.abs(z) > Z_LO) & (p["depth"] >= EDGE_SAFE_MM)
    n, lb, st, cen, mean, ok = _blobs(hot, r, z, ppm)
    p["specks"] = np.r_[False, ok][lb].astype(np.uint8)     # 細尺度抓到的點（粗尺度要先把它們挖掉；印刷的字也在裡面）
    p["ink_area"] = np.zeros(hot.shape, np.int8)
    printed = _border_ink(p, band, hot, r, z, ink)
    if printed.any():
        n, lb, st, cen, mean, ok = _blobs(hot & ~printed, r, z, ppm)
    if n <= 1:
        return []
    idx = np.arange(1, n)
    area_px = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    cx = np.clip(np.round(cen[1:, 0]).astype(int), 0, hot.shape[1] - 1)
    cy = np.clip(np.round(cen[1:, 1]).astype(int), 0, hot.shape[0] - 1)
    box = int(round(BUSY_BOX_MM * ppm)) | 1
    busy_map = cv2.boxFilter(hot.astype(np.float32), -1, (box, box), normalize=False)
    busy = busy_map[cy, cx]
    in_band = band[cy, cx]
    pe = np.clip((busy - area_px) / (box * box) / BUSY_FULL, 0, 1)
    pe[in_band] = 0.0                                       # 單色邊框：不該有印刷（印在上面的字已經拿掉了，_border_ink）
    pe_map = np.where(band, 0.0, np.clip(busy_map / (box * box) / BUSY_FULL, 0, 1))   # 每個位置的「這裡本來就有印刷」（給 findable 用）
    if expect is not None:
        pe = np.maximum(pe, np.where(in_band, 0.0, ndi.mean(expect, lb, idx)))
        pe_map = np.maximum(pe_map, np.where(band, 0.0, expect))
    p["pe_map"] = pe_map
    # 卡面上超過 3 mm 的一大片（商標的描邊、圖案的線條）是印刷；細而直的線留到下面再判
    big = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) / ppm
    strength = mean * np.sqrt(area_px / ppm ** 2)
    # 第 7e 輪：先把最後的 print_expected（下面迴圈裡的「沒有參考圖時大的當成印刷」、印刷框邊界）算好再排名、再取前 MAX_DETAIL 個。
    # 以前只用周圍的異常密度排名，清楚的照片光是印刷網點就超過 400 塊，後面真的會列出來的點被擠掉（20 面裡每一個背面都滿 400）；
    # 分數到不了 SCORE_MIN 的本來就不會列出來，也不會擋掉別的候選（_finish），所以先拿掉
    pe_fin = pe.copy()
    if expect is None:
        pe_fin = np.where(in_band, pe_fin, np.maximum(pe_fin, np.clip((big - BIG_MM) / BIG_MM, 0, 1)))
    pe_fin[near_frame[cy, cx]] = 1.0
    score = strength * (1 - pe_fin) ** PRINT_POWER
    ok_list = ok & (score >= SCORE_MIN)
    p["fine_capped"] = int(ok_list.sum()) > MAX_DETAIL
    order = np.argsort(-np.where(ok_list, score, -1))[:MAX_DETAIL]
    out = []
    for i in order:
        if not ok_list[i]:
            break
        x0, y0, w, h = st[i + 1, :4]
        m = lb[y0:y0 + h, x0:x0 + w] == i + 1
        yy, xx = np.nonzero(m)
        xs, ys = (x0 + xx) / ppm - MARGIN_MM, (y0 + yy) / ppm - MARGIN_MM
        length, width = _shape(xs, ys)
        rv = r[y0:y0 + h, x0:x0 + w][m]
        light = rv.mean() > 0 and float(p["r"][y0:y0 + h, x0:x0 + w][m].mean()) > -2.0   # 彩度掉但明顯比周圍暗（藍框上的黑點）：不是白點
        if length >= 1.0 and length >= LINE_RATIO * width:
            kind = "scratch-like line"
        elif max(length, width) < SPECK_MM:
            kind = "white speck" if light else "dark speck"
        else:
            kind = "whitening" if light else "dark mark"
        c = _candidate("border" if in_band[i] else "surface", _nearest_side(xs.mean(), ys.mean()), kind, xs, ys,
                       area_px[i] / ppm ** 2, contrast=float(rv.mean()), z=mean[i], size=length, width=width)
        c["print_expected"] = float(pe[i])
        if not in_band[i] and expect is None:               # 沒有參考圖：卡面上只信小的孤立點，大一點的都當成印刷
            c["print_expected"] = max(c["print_expected"], float(np.clip((big[i] - BIG_MM) / BIG_MM, 0, 1)))
        if near_frame[cy[i], cx[i]]:
            c["print_expected"] = 1.0                       # 印刷框本身的那條邊界
        if in_band[i] and _foil_spot(p, band, y0 + np.nonzero(m)[0], x0 + np.nonzero(m)[1]):
            c["foil"] = True
        if in_band[i] and expect is not None:
            c["ref_print"] = float(expect[y0:y0 + h, x0:x0 + w][m].mean())   # 第 23 輪：單色邊框上，官方圖同一個地方也印了東西（V 卡的條紋、進化圖示的外框）
        out.append(c)
    return out


HUG_MM = 0.8          # 線的中心離最近的那一邊不到 0.8 mm、和那一邊平行：切邊或評級盒內框被照到的亮線（第 7e 輪審查：9be7 正面左邊
                      # x 0.5–0.6 mm 三條「像刮痕的細線」，放大是切邊；卡主確認的 Sylveon 背面指甲壓痕離上邊 1.0 mm 以上）


def _hugs_outline(c):
    side = _nearest_side(c["x_mm"], c["y_mm"])
    d = {"left": c["x_mm"], "right": CARD_W_MM - c["x_mm"], "top": c["y_mm"], "bottom": CARD_H_MM - c["y_mm"]}[side]
    return d < HUG_MM and (side in ("left", "right")) == (c["h_mm"] > c["w_mm"])


def _nearest_side(x, y):
    d = {"left": x, "right": CARD_W_MM - x, "top": y, "bottom": CARD_H_MM - y}
    return min(d, key=d.get)


# ---------------------------------------------------------------- 粗尺度：邊框上的線狀痕跡（刮痕、指甲壓痕）和大一點的污漬

COARSE_PPM = 10.0     # 0.1 mm 一個像素：壓痕寬 0.1–0.3 mm、長幾 mm，在這個尺度雜訊已經平均掉
SURROUND_MM = 1.5     # 和周圍 1.5 mm（高斯 σ）的平均比
LINE_MM = 3.0         # 線狀濾波器長度 3 mm
N_ORIENT = 12         # 12 個方向（每 15 度）
LINE_PX = 5           # 線寬 0.5 mm（壓痕是一條寬 0.3–1 mm 的亮帶或暗帶，不是細線）
DISC_PX = 9           # 圓的直徑 0.9 mm
ZL_LO, ZL_HI = 3.0, 4.0   # 線狀反應的門檻（穩健 z）：從 4.0 的核心往外長到 3.0。3 mm × 0.5 mm、門檻 4.0 時
                          # 乾淨的 pikachu_back 是 0 個、back_landscape 的指甲痕是粗尺度候選的第 1、2 名（見 out/build/damage/coarse_sweep.txt）


COARSE_FLOOR = 0.5    # 粗尺度的雜訊至少當成 0.5 L*：5 張真的照片量到 0.97–1.34；比這個還平的影像（合成圖、掃描檔）
                      # 不該因為「太乾淨」就把 0.2 L* 的起伏當成痕跡
COARSE_CONTRAST = 1.0  # 粗尺度的痕跡平均至少差 1 L*（真照片上列出來的最低是 1.7；不到 1 L* 肉眼看不到）
COARSE_MIN = 2.6      # 粗尺度的痕跡強度要 ≥ 2.6：sylveon_front 黃邊框上 4 個放大也看不到東西的候選是 2.0–2.4，
                      # back_landscape 指甲壓痕的主段是 3.4（另一段 2.5 因此不單獨列出）


LINE_MAX_W_MM = 0.75  # 粗尺度的「線」最寬 0.75 mm：比這個寬的是一整片（光線不均、污漬），不是壓痕。實測 back_landscape 的指甲壓痕 0.41 mm；
                      # NEW 背面左邊 61.7 mm、正面右邊 46.0 mm 驗收時判定是假的兩條是 1.85、1.07 mm（見 out/build/wf5/detect/item4_*）。
                      # 第 7e 輪（舊值 1.0）：拿掉舊遮罩以後 20 面的粗尺度「線」（out/build/wf7e/mask/lines.txt）：卡主確認的（c886 背面指甲壓痕）0.57 mm；
                      # 0.82–0.99 mm 的 11 條都在確認不是傷的地方（污漬 C、評級盒 6 條）、白霧裡（4 條）或放大看不到東西（927c 正面右邊 64.8 mm）；
                      # 中間 0.58–0.68 mm 沒有確認的。0.75 取 0.68 和 0.82 中間
STEP_OFF_MM = 0.8     # 判斷「是線還是台階」時，往線的兩側各退 0.8 mm 量亮度
STEP_RATIO = 1.0      # 兩側亮度差 > 線本身的對比 = 台階（陰影邊界）。台階在濾波後留下的對比最多是台階高度的一半，所以台階的比值 ≥ 2、線的比值接近 0


def _line_kernels():
    n = int(LINE_MM * COARSE_PPM) | 1
    out = []
    for i in range(N_ORIENT):
        a = np.pi * i / N_ORIENT
        k = np.zeros((n, n), np.float32)
        c, d = n // 2, (n // 2) * np.array([np.cos(a), np.sin(a)])
        cv2.line(k, tuple(np.round(c - d).astype(int)), tuple(np.round(c + d).astype(int)), 1.0, LINE_PX)
        out.append(k)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DISC_PX, DISC_PX)).astype(np.float32)   # 圓：污漬、凹點
    return out + [np.pad(disc, (n - DISC_PX) // 2)]


FRAME_LINE_MM = 0.5   # 粗尺度的線離印刷框邊界那一圈（near_frame）0.5 mm 內、和那一邊平行：是印刷框的邊界，不是傷（第 7e 輪審查：
                      # d880 正面左邊 1.45, 4.55 mm 那條 3.85 mm 的「壓痕或線」貼著銀色印刷框的開頭，放大看不到東西，舊遮罩拿掉以後分數 2.82 → 3.49）


def _along_frame(c, xs, ys, near_frame, ppm):
    """這條粗尺度的線是不是印刷框的邊界：和最近的那一邊平行，而且一半以上的像素離 near_frame 不到 FRAME_LINE_MM。"""
    if (c["where"] in ("left", "right")) != (c["h_mm"] > c["w_mm"]):
        return False
    r = int(round(FRAME_LINE_MM * ppm))
    h, w = near_frame.shape
    ix = np.clip(np.round((xs + MARGIN_MM) * ppm).astype(int), 0, w - 1)
    iy = np.clip(np.round((ys + MARGIN_MM) * ppm).astype(int), 0, h - 1)
    x0, x1, y0, y1 = max(ix.min() - r, 0), min(ix.max() + r + 1, w), max(iy.min() - r, 0), min(iy.max() + r + 1, h)
    near = cv2.dilate(near_frame[y0:y1, x0:x1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return float(near[iy - y0, ix - x0].mean()) >= 0.5


TEXT_FRAC = 0.35      # 粗尺度的痕跡 35% 以上在印刷字上、明暗也和字一樣，才問是不是字。實測有官方圖的字（b678 縮小、模糊 6 種，畫的字 12 種）0.39–1.0


def _band_marks(p, band, glare, near_frame, expect=None):
    """邊框帶上有結構的痕跡。回傳候選 list。第 19 輪：糊掉的印刷字細尺度抓不到，會在這裡變成壓痕或污漬：多半在字上（TEXT_FRAC）、
    把字挖掉再找一次那裡就沒有東西的，是字。挖掉再找只用來問這件事：直接挖掉再判，沒有字的地方的分數也會跟著變。"""
    found = _coarse_marks(p, band, glare, near_frame, expect)
    if any(f >= TEXT_FRAC for _, f in found):
        rest = [c for c, _ in _coarse_marks(dict(p), band & (p["ink_area"] == 0), glare, near_frame)]
        touch = lambda a, b: all(abs(a[k] - b[k]) <= (a[s] + b[s]) / 2 for k, s in (("x_mm", "w_mm"), ("y_mm", "h_mm")))
        found = [(c, f) for c, f in found if f < TEXT_FRAC or any(touch(c, d) for d in rest)]
    return [c for c, _ in found]


def _coarse_marks(p, band, glare, near_frame, expect=None):
    """回傳 [(候選, 落在同樣明暗的印刷字上的比例)]。細尺度已經抓到的點先挖掉，這裡只看剩下的淡痕跡。"""
    ppm = p["ppm"]
    h, w = band.shape
    size = (int(round(w * COARSE_PPM / ppm)), int(round(h * COARSE_PPM / ppm)))
    k = 2 * int(round(0.15 * ppm)) + 1
    m = band & ~glare & ~(cv2.dilate(p["specks"], np.ones((k, k), np.uint8)) > 0)
    wt = cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    Lc = cv2.resize(p["L"] * m, size, interpolation=cv2.INTER_AREA) / np.maximum(wt, 1e-3)
    ok = (wt > 0.6).astype(np.float32)
    if ok.sum() < 200:
        return []
    mean, _ = _mblur(Lc, ok, SURROUND_MM * COARSE_PPM)
    rc = (Lc - mean) * ok
    # 每一邊、每個深度（0.1 mm 一格）扣掉整條邊的中位數：沿著外緣或印刷框的那種「整條都有」的漸層不是傷痕
    key = (cv2.resize(p["side"], size, interpolation=cv2.INTER_NEAREST).astype(np.int32) * 1000
           + np.round(cv2.resize(p["depth"], size, interpolation=cv2.INTER_AREA) * COARSE_PPM).astype(np.int32))
    sel = ok > 0
    ids, inv = np.unique(key[sel], return_inverse=True)
    rc[sel] -= ndi.median(rc[sel], inv, np.arange(len(ids)))[inv]
    mad = p["coarse_mad"] = max(float(np.median(np.abs(rc[ok > 0])) * 1.4826), COARSE_FLOOR)
    sig, _ = _mblur(np.minimum(np.abs(rc), 3 * mad), ok, 1.5 * COARSE_PPM)
    zc = rc / np.maximum(1.2533 * sig, 0.5 * mad)
    best = np.zeros_like(zc)
    text = {s: cv2.resize((p["ink_area"] == s).astype(np.float32), size, interpolation=cv2.INTER_AREA) for s in (1, -1)}
    for k in _line_kernels():
        num = cv2.filter2D(zc, -1, k)
        cnt = cv2.filter2D(ok, -1, k)
        valid = (cnt >= 0.6 * k.sum()) & (ok > 0)
        if valid.sum() < 100:
            continue
        resp = np.where(valid, num / np.sqrt(np.maximum(cnt, 1.0)), 0)
        s = float(np.median(np.abs(resp[valid])) * 1.4826) + 1e-6       # 相鄰像素的雜訊有相關：重新正規化
        best = np.where(np.abs(resp / s) > np.abs(best), resp / s, best)
    lb, n = ndi.label(np.abs(best) > ZL_LO)
    if expect is not None:
        r = 2 * int(round(FRAME_LINE_MM * ppm)) + 1
        printed = cv2.dilate((expect >= MOSTLY_PRINT).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    out = []
    for j, sl in enumerate(ndi.find_objects(lb), 1):
        reg = lb[sl] == j
        zz = np.abs(best[sl][reg])
        if zz.max() < ZL_HI:
            continue
        core = reg & (np.abs(zc[sl]) > 1.5)                 # 濾波器會把線拉長：用原本的殘差圈出真正的範圍
        if core.sum() < 3:
            core = reg
        yy, xx = np.nonzero(core)
        xs = (sl[1].start + xx + 0.5) / COARSE_PPM - MARGIN_MM
        ys = (sl[0].start + yy + 0.5) / COARSE_PPM - MARGIN_MM
        length, width = _shape(xs, ys)
        rv = rc[sl][core]
        line = length >= 1.0 and length >= 2.0 * width and width <= LINE_MAX_W_MM
        kind = "pressure mark / line" if line else ("stain / dent" if max(length, width) < 3.0 else "discoloured area")
        c = _candidate("border", _nearest_side(xs.mean(), ys.mean()), kind, xs, ys, core.sum() / COARSE_PPM ** 2,
                       contrast=float(np.abs(rv).mean()), z=float(zz.mean()), size=length, width=width)
        c["scale"] = "coarse"
        if line and _along_frame(c, xs, ys, near_frame, ppm):
            c["print_expected"] = 1.0                       # 印刷框本身的那條邊界（和細尺度的 near_frame 一樣）
        at = lambda v, n: np.clip(np.round((v + MARGIN_MM) * ppm).astype(int), 0, n - 1)
        if _foil_spot(p, band, at(ys, h), at(xs, w)):
            c["foil"] = True
        if expect is not None:                              # 第 23 輪：和細尺度的 ref_print 一樣；0.1 mm 一格的淡痕跡會糊到旁邊，離官方圖的印刷 FRAME_LINE_MM 內都算
            c["ref_print"] = float(printed[at(ys, h), at(xs, w)].mean())
        if c["anomaly_strength"] >= COARSE_MIN and c["contrast"] >= COARSE_CONTRAST:
            if _is_step(Lc, ok, xx + sl[1].start, yy + sl[0].start, length, width, c["contrast"]):
                p["shadow_edges"] = p.get("shadow_edges", 0) + 1
            else:
                out.append((c, float(text[1 if rv.mean() > 0 else -1][sl][core].mean())))
    return out


def _is_step(Lc, ok, xx, yy, length, width, contrast):
    """這條「線」其實是不是一個亮度的台階（陰影的邊界橫過邊框）：往它的兩側（或兩端）各退 STEP_OFF_MM，兩邊的亮度差比它本身的對比還大就是台階。

    真的壓痕、刮痕兩側和兩端都是同一個亮度。斜斜橫過邊框的陰影邊界會變成一條沿著邊框的長條，所以兩端也要量。
    有一側不在邊框帶裡（緊貼外緣的痕跡）那個方向就量不到；兩個方向都量不到時照舊當成線。
    """
    pts = np.stack([xx, yy], 1).astype(np.float32)
    mid = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mid, full_matrices=False)
    along = (pts - mid) @ vt[0]
    for axis, half, sel in ((np.array([-vt[0, 1], vt[0, 0]]), width / 2, (pts, pts)),
                            (vt[0], 0.0, (pts[along >= np.percentile(along, 80)], pts[along <= np.percentile(along, 20)]))):
        off = (half + STEP_OFF_MM) * COARSE_PPM * axis
        side = []
        for sgn, part in zip((1, -1), sel):
            q = np.round(part + sgn * off).astype(int)
            q = q[(q[:, 0] >= 0) & (q[:, 0] < ok.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < ok.shape[0])]
            q = q[ok[q[:, 1], q[:, 0]] > 0]
            if len(q) >= 0.5 * len(part):
                side.append(float(np.median(Lc[q[:, 1], q[:, 0]])))
        if len(side) == 2 and abs(side[0] - side[1]) > STEP_RATIO * contrast:
            return True
    return False


# ---------------------------------------------------------------- 主流程

SPECK_TEST_MM = 0.3   # findable 用的「一個 0.3 mm 露出白紙的點」


def _findable(p, band, glare, expect):
    """這一面實際檢查得到什麼（第 7e 輪）：遮罩外不等於什麼都檢查得到。給判定的文字用，不影響候選。

    speck_fraction = 一個 SPECK_TEST_MM 的白點（白紙）會被列出來的面積比例：不在遮罩裡、比周圍亮得夠（_glare 的看不到）、
      而且照細尺度的分數算法（z × √面積 ×（1 − 這裡本來就有印刷的程度）²）到得了 SCORE_MIN。卡面的印刷越密，print_expected 越高，
      白點就算看得到也不會列出來（沒有參考圖時更是如此）。
    surface_lines = 卡面上的線（刮痕）有沒有辦法判：要有對得上的參考圖（官方圖或背面模型）；沒有時卡面上超過 BIG_MM 的痕跡一律當成印刷。"""
    inside = p["depth"] >= EDGE_SAFE_MM
    z = p["head"] / p["sigma"]
    area = np.pi * (SPECK_TEST_MM / 2) ** 2
    ok = inside & ~glare & (p["head"] >= p["need"]) & (z * np.sqrt(area) * (1 - p["pe_map"]) ** PRINT_POWER >= SCORE_MIN)
    frac = lambda m: round(float((ok & m).sum()) / max(float(m.sum()), 1.0), 4)
    card_px = max(float((p["mask"] > 0).sum()), 1.0)
    return {"mask_fraction": round(p["glare_share"], 4),
            "mask_parts": {k: round(float((v & (p["mask"] > 0)).sum()) / card_px, 4) for k, v in p["mask_parts"].items()},
            "white_L": round(p["white_L"], 1),
            "speck_fraction": frac(inside), "speck_fraction_surface": frac(inside & ~band),
            "speck_fraction_border": frac(inside & band) if band.any() else None,
            "speck_fraction_border_side": {s: frac(inside & band & (p["side"] == i)) if (band & (p["side"] == i)).any() else None
                                           for i, s in enumerate(SIDES)},
            "surface_lines": expect is not None,
            "fine_capped": bool(p.get("fine_capped")),
            "capped": int(p.get("capped", 0)),                # 超過 MAX_CANDIDATES（收成一行的小白點是 MAX_DUST）沒有列出來的個數
            "foil_hot": p.get("foil_hot", {})}

SCORE_MIN = 2.0       # 分數低於 2.0 不列：乾淨的 pikachu_back 上雜訊造成的小點最高 1.70（17 個都在 1.0–1.7，放大看都不是東西），
                      # sylveon_back 看得見的白點最低 2.12（見 out/build/damage/operating_point.txt）
MIN_FRAME_SIDES = 3   # 印刷框至少要在 3 條邊找到，才當成有單色邊框（邊框帶照單色邊框判白點、白邊）。實測 15 張真實照片（out/build/wf5/fix/frames.txt）：
                      # 有邊框的 13 面找到 3–4 條（反光蓋住一條時是 3：NEW、APP 背面上邊，back_landscape 右邊）；
                      # 滿版的 Umbreon 正面 0 條和 2 條（UMB1 的下邊、左邊是閃膜圖案裡的線，那裡的 6.29「白邊」是閃粉）
GLARE_SIDE_FRAC = 0.2  # 第 5b 輪：沒找到印刷框的那條邊，最外圈（REF_MM 深）有 20% 以上是「邊框的顏色」或「邊框色上蓋了白霧」（比邊框亮 VEIL_DL、
                      # 彩度低 VEIL_DC，而且落在 Lab 裡「邊框色→白色」那條線的 FRAME_DE 內）= 有邊框、只是被反光擋住，照樣算一條邊。只找到 2 條就判滿版卡的話，兩條邊被白霧蓋住的有框卡也會變成滿版卡。
                      # 實測（out/build/wf5b/repair/frame_probe.txt，15 張真實照片）：真實有框卡被反光擋住的邊（NEW、APP 背面上邊、back_landscape 右邊）
                      # 0.73、1.00、0.74；在每一張有框的真實照片上畫白霧蓋住兩條邊（上+右、下+左），擋住的邊最低 0.24（那一次另一條邊 1.00，
                      # 照樣湊滿 3 條）、其他 0.95 以上；
                      # 滿版的 UMB1 正面沒找到的上邊、右邊 0.03、0.01（UMB2 正面一條都沒找到，沒有邊框色可比，照舊是滿版卡）。0.2 在兩群中間偏低。
MAX_CANDIDATES = 30
MAX_DUST = 200        # 收成一行的小白點最多記這麼多（只影響「另有 N 個小點」的數字；c886 背面約 200 個）
SPECK_GROUP = 2       # 1 mm 內只有這麼多個別的小白點：還算一粒一粒的灰塵（孤立）
PRINT_POWER = 2       # score = anomaly_strength × (1 − print_expected)²：平方讓正常印刷壓得更低
CLASS_TEXT = {"damage": "傷痕", "stain": "疑似污漬／髒汙（可能擦得掉）：清潔後重拍再判",
              "unsure": "污漬或小凹點，分不出來：清潔後重拍，還在就當成傷"}
RIM_SPECK_TEXT = "外緣上的小白點：可能是灰塵，也可能是小缺口。把灰塵吹掉再拍一次，還在就當成傷"
OWN_SPARK_TEXT = "一路白到切邊：可能是磨得比較深的白，也可能是印刷或反光，分不出來"      # 第 14 輪
NICK_SHADOW_TEXT = "切邊上的小白點：可是這一邊外面有暗帶，分不出是陰影還是卡片的邊，量到的外緣可能偏了，這個點不一定在切邊上，分不出來"   # 第 13 輪 R13-4
NICK_TEXT = "切邊上的小白點，看起來像小缺口：切邊上的灰塵看起來也會一樣，把灰塵吹掉再拍一次就能確定；還在的話，多半是缺口露出了白色的紙芯"   # 第 5c 輪：先講可能是灰塵，再講紙芯
# 第 7e 輪：以前整片擋掉的兩種地方，現在照樣判，但單張照片分不出來的不當成確定的傷（改列「分不出來」）：
# 邊框上的白霧裡（_band_glare）：白霧裡的反光顆粒排成的亮線、白霧的漸層，和刮痕、壓痕長得一樣（不加這條時 20 面裡白霧中新列成傷的 11 條線，
# 卡主確認的只有 c886 背面上邊指甲壓痕的 2 段，同一道壓痕另外 2 段在白霧外照樣是傷；out/build/wf7e/mask/band_veil_orig.txt）；
# 隔著評級盒的塑膠（card.locate 的 slab）：塑膠上的細刮痕和卡片上的線分不出來（不加這條時 9be7 正面、背面新列成傷的 8 條，卡是真的 PSA 10）
VEIL_TEXT = "邊框上有一片反光：這裡的細線、亮點和反光的顆粒分不出來。換個角度再拍一張（或拍掃光影片），還在就當成傷"
PLASTIC_TEXT = "隔著評級盒的塑膠看到的細線：可能是塑膠上的刮痕，分不出來"
# 細尺度不到 SHORT_LINE_MM 長的「線」：拿掉舊遮罩以後，Umbreon 背面閃亮的藍框上幾顆亮點排在一起也會變成 1.1–1.3 mm 的「線」。
# 20 面裡不到 1.5 mm 的細線 10 條，沒有一條是卡主確認的傷（評級盒 2、白霧 4、Umbreon 背面 2、Umbreon 正面閃膜 2）；
# 卡主確認的指甲壓痕各段 1.57–2.12 mm（out/build/wf7e/mask/lines.txt）。兩群只差 0.16 mm，是目前資料能給的最好的切點
SHORT_LINE_MM = 1.5
SHORT_LINE_TEXT = "很短的一條：可能是幾顆亮點排在一起，分不出來"
_CLASS = {"whitening": "damage", "edge nick": "damage", "scratch-like line": "damage", "pressure mark / line": "damage",
          "white speck": "unsure", "dark speck": "unsure", "stain / dent": "unsure",
          "dark mark": "stain", "discoloured area": "stain"}


_CORNER_SIDES = {"TL": ("top", "left"), "TR": ("top", "right"), "BR": ("bottom", "right"), "BL": ("bottom", "left")}


def _padded(e, p):
    """參考圖模組的影像沒有留邊：補成和 p 的影像一樣大。"""
    pad = int(round(MARGIN_MM * p["ppm"]))
    full = np.zeros(p["mask"].shape, np.float32)
    hh, ww = min(e.shape[0], full.shape[0] - pad), min(e.shape[1], full.shape[1] - pad)
    full[pad:pad + hh, pad:pad + ww] = e[:hh, :ww]
    return full


def _expectation(rgb, loc, p, face):
    """參考圖模組（另一個檔案，可能不存在）給的 print_expected 圖；沒有就回傳 None。"""
    try:
        from . import reference
        e = reference.print_expectation(rgb, loc, p["ppm"], face)
        if e is None:
            return None
        return _padded(np.asarray(e, np.float32), p)
    except Exception:
        return None


def _official_ink(rgb, loc, p, face):
    """官方圖的墨（reference.print_ink），和 p 的影像一樣大；沒有對得上的官方圖回傳 None。"""
    try:
        from . import reference
        e = reference.print_ink(rgb, loc, p["ppm"], face)
        return None if e is None else _padded(e, p)
    except Exception:
        return None


def _overlap(a, b, tol=0.2):
    return (abs(a["x_mm"] - b["x_mm"]) <= (a["w_mm"] + b["w_mm"]) / 2 + tol
            and abs(a["y_mm"] - b["y_mm"]) <= (a["h_mm"] + b["h_mm"]) / 2 + tol)


def same_place(a, b, tol):
    """兩個候選（不同照片、不同方法來的）是不是同一個東西：外框疊在一起（容許 tol mm），而且大小差不到 3 倍。

    只看外框會把一整條 40 mm 的白邊和它旁邊 0.6 mm 內的指甲壓痕當成同一個，壓痕就不見了；
    所以比最長邊（不到 1 mm 的當 1 mm）：整條白邊對一個小點、一道 3.6 mm 的壓痕對一個 0.4 mm 的點，都各自留著。
    """
    sa, sb = max(a["w_mm"], a["h_mm"], 1.0), max(b["w_mm"], b["h_mm"], 1.0)
    return _overlap(a, b, tol) and max(sa, sb) <= 3.0 * min(sa, sb)


def _finish(cands, p, glare):
    """算分數、分類、去掉重複、排序。回傳 (傷痕候選, 污漬／分不出來的候選, 反光區裡的候選)。"""
    ppm = p["ppm"]
    h, w = glare.shape
    for c in cands:
        ix = int(np.clip(round((c["x_mm"] + MARGIN_MM) * ppm), 0, w - 1))
        iy = int(np.clip(round((c["y_mm"] + MARGIN_MM) * ppm), 0, h - 1))
        c["glare"] = (bool(glare[iy, ix]) and not c.get("in_veil") and not c.get("inner")) or bool(c.get("lit_edge")) or bool(c.get("foil_art"))
        c["score"] = c["strength"] = c["anomaly_strength"] * (1 - c["print_expected"]) ** PRINT_POWER
        if c.get("rim_speck"):
            if c["score"] < RIM_SPECK_MIN_SCORE:
                del c["rim_speck"]
            elif (c.get("depth_mm") or [1.0])[0] <= RIM_ON_EDGE_MM:
                c["kind"] = "edge nick"                     # 碰到切邊：小缺口（傷）
            else:
                c["kind"] = "white speck"                   # 整個在邊框上：灰塵或白點，分不出來
        c["class"] = _CLASS[c["kind"]]
        c["class_text"] = ((NICK_TEXT if c["kind"] == "edge nick" else RIM_SPECK_TEXT) if c.get("rim_speck")
                           else CLASS_TEXT[c["class"]])
        if c["class"] == "damage" and (c.get("in_band_veil") or c.get("through_plastic") or c.get("short_line")):
            c["class"], c["class_text"] = "unsure", (PLASTIC_TEXT if c.get("through_plastic") else VEIL_TEXT if c.get("in_band_veil")
                                                     else SHORT_LINE_TEXT)
        if c["class"] == "damage" and c.get("own_spark"):
            c["class"], c["class_text"] = "unsure", OWN_SPARK_TEXT
        if c["kind"] == "edge nick" and c.get("edge_unsure"):
            c["class"], c["class_text"] = "unsure", NICK_SHADOW_TEXT
        c["id"] = "%s-%s-x%03d-y%03d" % (c["zone"], c["where"], round(c["x_mm"] * 10), round(c["y_mm"] * 10))
        sure = c["zone"] != "surface" and c["print_expected"] < 0.2
        c["confidence"] = "高" if sure and c["score"] >= 3 * SCORE_MIN else "中" if sure else "低"
    cands.sort(key=lambda c: (c["glare"], c["class"] != "damage", -c["score"]))   # 判得了的先留：反光區裡的候選不能把同一個地方判得了的擠掉；
    # 同一個地方的傷痕也先留（第 7e 輪：白霧裡的線改列「分不出來」以後，不能把同一個角上外緣找到的磨白擠掉）
    kept = []                                               # （白霧裡的磨白，細尺度在同一個位置也看到一條「線」，但那條線在反光區裡）
    for c in cands:                                         # 同一個地方被兩種方法抓到：留分數高的
        if c["score"] >= SCORE_MIN and not any(_overlap(c, k) for k in kept):
            kept.append(c)
    for c in kept:
        if c["kind"] == "white speck":
            # 第 7e 輪：小白點（灰塵、印刷的白點、很小的缺口，單張照片分不出來）。照舊列「分不出來」，另外標出來，
            # 讓整張卡合起來時可以把只看到一次的收起來：speck_mm = 最長的那一邊，contrast 照舊，isolated = 1 mm 內沒有別的候選
            c["small_speck"] = True
            c["speck_mm"] = round(max(c.get("shape_mm") or [c["size_mm"], c["width_mm"]]), 3)
            near = [o for o in kept if o is not c and _overlap(c, o, RIM_SPECK_GAP_MM)]
            # 旁邊只有一兩個別的小白點：兩三粒灰塵（第 7e 輪審查：c886 背面 0.9, 83.9 和 2.2, 83.9 兩粒相距 1.3 mm，誰都不算孤立，兩粒都列成疑似污漬）
            c["speck_isolated"] = len(near) <= SPECK_GROUP and all(o["kind"] == "white speck" for o in near)
    seen = [c for c in kept if not c["glare"]]
    dmg, other = [c for c in seen if c["class"] == "damage"], [c for c in seen if c["class"] != "damage"]
    dust = [c for c in other if c.get("small_speck") and (c["speck_isolated"] or c.get("in_band_veil"))]   # 判定會收成一行的小白點（grade.dust_like）
    listed = [c for c in other if c not in dust]
    p["capped"] = max(len(dmg) - MAX_CANDIDATES, 0) + max(len(listed) - MAX_CANDIDATES, 0) + max(len(dust) - MAX_DUST, 0)
    # 上限只擋會列出來的：收成一行的小白點另外算（第 7e 輪審查：四個背面的 30 筆上限把污漬和小白點默默截掉，「另有 N 個小點」少算）
    return (dmg[:MAX_CANDIDATES], sorted(listed[:MAX_CANDIDATES] + dust[:MAX_DUST], key=lambda c: -c["score"]),
            [c for c in kept if c["glare"]][:MAX_CANDIDATES])


# 第 23 輪：程式自己的數字就說不是傷的（grade 收成一行，不算傷、不進範圍）和分不出來的（列「分不出來」）。不放在 detect 裡：service 讀的是 detect 的分類
NOT_TEXT = {"outside": "這塊亮的在切邊外面（桌面、手指或保護套），不在卡片上", "print": "和正常的印刷對得上，不是傷",
            "foil": "這塊的顏色比邊框還鮮豔，是閃膜的彩色反光；磨白露出來的是白紙，不會有顏色",
            "glitter": "這一面到處都是差不多的小亮點：多半是卡片的亮粉或閃紋",
            "lighting": "同一次拍的好幾張不同的卡，在同一個位置都有：多半是燈光"}
SWEEP_SURE, SWEEP_DOUBT = 6.0, 3.0    # 掃光影片裡比兩邊的切邊白多少（glint.shown，ΔE）。59 次掃描的背面（不含等成績的）沒有記號的切邊 6275 段，
                      # 0.9%、3.1% 到得了。看過像真磨白的 32 塊有 11 塊到 6，看過像切邊反光的 20 塊有 2 塊。只能用來說「影片也看得到」：
                      # 確認是真的最低 −3.4（461a 背面右下角），量不到不代表不是傷
LIKELY = ("glitter", "lighting")      # 靠「很多個」推的，沒有一個一個確認：一樣收成一行，但當成分不出來的小點算進範圍（最低放到 9）、信心不給「高」
RIM_LIGHT_TEXT = "只有切邊最外面一條細細的白，沒有比旁邊的切邊亮多少：分不出是磨白還是切邊的反光，先不當成確定的傷"
NO_REF_TEXT = "這張卡沒有官方圖可以比，分不出是印刷的圖案還是傷，先不當成確定的傷"
MOSTLY_PRINT = 0.5    # 一半以上是印刷


def settle(c, face, no_ref=False):
    """候選 c 有理由不是傷、不是污漬時改分類（直接改 c）。no_ref = 這是沒有官方圖可以比的正面：卡面、邊框上照片看到的不能排除是印刷。
    ref_print 只用在正面、圓角以外的傷：背面模型在空白的藍框上、官方圖在圓角外面的白底上都有值，那裡其實沒有印東西（92 個裡看過 62 個）。"""
    hurt = c["class"] == "damage"
    if c["class"] == "slab_ref":
        return
    swept = c.get("source") == "sweep"                      # 掃光量的是凹凸不是顏色：印刷的圖案上一樣會有摺痕和壓痕
    corner = all(min(v, size - v) < CORNER_R_MM for v, size in ((c["x_mm"], CARD_W_MM), (c["y_mm"], CARD_H_MM)))
    printed = hurt and not swept and max(c.get("ref_print", 0.0) if face == "front" and not corner else 0.0, c.get("print_expected") or 0.0)
    why = "outside" if c.get("outside") else "foil" if c.get("foil") else "print" if printed >= MOSTLY_PRINT else None
    if why:
        c.update({"class": "unsure", "class_text": NOT_TEXT[why], "not_damage": why})
    elif hurt and (c.get("rim_light") and c.get("sweep_white", 0) < SWEEP_DOUBT or no_ref and c["zone"] in ("border", "surface") and not swept):
        c.update({"class": "unsure", "class_text": NO_REF_TEXT if no_ref and c["zone"] in ("border", "surface") else RIM_LIGHT_TEXT, "doubtful": True})


def _summary(cands, stains, unjudged, glare_zones, p, frame):
    n = {k: sum(c["class"] == k for c in cands + stains) for k in ("damage", "stain", "unsure")}
    glare_pct = 100.0 * p["glare_share"]
    notes = ["壓痕、凹痕是光影，不是顏色：單張照片可能完全看不到，要換個光線角度再拍一張，或拍掃光影片"]
    if glare_zones:
        notes.append("這張照片有 %.0f%% 的地方看不到露出白紙的傷（過曝、反光太亮、印刷網點或閃膜顆粒太粗，或閃膜邊框；裡面另有 %d 個候選沒有列入排名）" % (glare_pct, len(unjudged)))
    if not any(frame.values()) or p.get("full_art"):
        notes.append("找不到單色邊框（滿版卡）：邊框的檢查沒有做")
    if p.get("shadow_edges"):
        notes.append("有陰影的邊界橫過邊框（%d 處）：那不是傷痕，沒有列出來；陰影裡的小傷痕比較難看到" % p["shadow_edges"])
    clean = n["stain"] + n["unsure"]
    if n["damage"]:
        verdict = "找到 %d 處傷痕" % n["damage"] + ("，另有 %d 處要清潔後重拍再判" % clean if clean else "")
    elif clean:
        verdict = "沒有找到確定的傷痕，但有 %d 處疑似污漬或小凹點：清潔後重拍，才能說這一面是乾淨的" % clean
    else:
        verdict = "這張照片裡沒有找到傷痕" + ("（反光區除外）" if glare_zones else "")
    return {"verdict": verdict, "n_damage": n["damage"], "n_stain": n["stain"], "n_unsure": n["unsure"],
            "n_unjudged_in_glare": len(unjudged), "glare_percent": glare_pct, "px_per_mm": p["ppm"], "notes": notes,
            "full_art": bool(p.get("full_art"))}


def detect(rgb, loc, face=None, strip=None):
    """找傷痕。rgb = float 0–1 的原圖；loc = card.locate 的結果；face = "front" | "back" | None（只傳給參考圖模組）。

    回傳 {"candidates", "stains", "unjudged", "zones", "summary"}：
      candidates  傷痕候選（class = damage），分數高的在前，最多 MAX_CANDIDATES 個，不含反光區裡的
      stains      另外列的候選：疑似污漬（class = stain）和「污漬或小凹點，分不出來」（class = unsure）。
                  這些不當成傷痕扣分，判定文字會寫「有幾處要清潔後重拍再判」
      unjudged    落在反光區裡的候選（glare = True）：不算分、不進排名
      zones       {"glare": [...], "corners": {"TL"..}, "edges": {"top"..}, "border_mm": {...}}
      summary     {"verdict", "n_damage", "n_stain", "n_unsure", "n_unjudged_in_glare", "glare_percent", "px_per_mm", "notes"}
    每個候選：id、x_mm、y_mm（外框中心，卡片座標）、w_mm、h_mm、zone（corner/edge/border/surface）、where（哪個角或哪一邊）、
      kind、class（damage/stain/unsure）、class_text、anomaly_strength、print_expected、score（= strength）、
      area_mm2、size_mm（長）、width_mm、contrast（L* 或 ΔE）、glare、confidence、source。
    strip（可省略）：給一個空的 dict，裡面會放照片外緣的帶子和角上每一個候選的位置（marks：{候選 id: 遮罩}），給 glint.check 拿掃光影片對質；結果本身不變。
    """
    p = _prep(rgb, loc)
    _residual(p)
    frame = _frame(p, loc)
    p["full_art"] = _full_art(p, loc, frame)               # 滿版卡：找到的「印刷框」是圖案裡的線（被反光擋住的有框邊照樣算一條）
    band, near_frame = _band_mask(p, loc, frame)
    glare, glare_zones = _glare(p, band)
    # 邊框上的白霧（第 7e 輪）：不再整片當成判不了，白霧裡照樣用「露出白紙的點看不看得到」判（_glare 已經算進去）；
    # 白霧只用來讓外緣換一套比法（_ring_whitening 的 soft）
    veil, _ = _band_glare(p, band)
    texture = _texture_mask(p) | veil                       # 背面模型門檻用的舊遮罩（_texture_mask）：舊的閃膜邊框也是照它算的
    texture |= _band_foil(p, band, texture)[0]
    foil, foil_zones = _band_foil(p, band, glare | veil)
    soft = veil & ~glare & ~foil                            # 只有白霧、沒有顆粒的反光
    glare, glare_zones = glare | foil, glare_zones + foil_zones
    p["mask_parts"]["foil"] = foil
    p["band_veil"] = veil
    p["glare_share"] = float((glare & (p["mask"] > 0)).sum()) / max(float((p["mask"] > 0).sum()), 1.0)
    plain = [] if p["full_art"] or (loc.get("slab") or {}).get("in_slab") else [s for s in SIDES if frame[s]]
    p["plain_zones"] = plain + [c for c, two in _CORNER_SIDES.items() if set(two) <= set(plain)]      # 量得到印刷框的邊、和兩邊都有的角（_spark）
    ring, ring_stats = _ring_whitening(rgb, loc, p, glare | soft, soft)
    expect = _expectation(rgb, loc, p, face)
    cands = ring + _fine_blobs(p, band, near_frame, expect, _official_ink(rgb, loc, p, face)) + _band_marks(p, band, glare, near_frame, expect)
    plastic = bool((loc.get("slab") or {}).get("in_slab"))
    h, w = veil.shape
    moved = {s for s in SIDES if "shadow_unsure_mm" in ((loc.get("edges") or {}).get(s) or {})}   # 外緣的位置自己就不確定的邊（card.locate 的 shadow_unsure）
    for c in ring:
        if moved & set(_CORNER_SIDES.get(c["where"], (c["where"],))):
            c["edge_unsure"] = True                         # 切邊上的小缺口：那一邊是不是切邊都不知道（見 NICK_SHADOW_TEXT）
    for c in cands:
        if c["zone"] not in ("border", "surface"):
            continue
        if veil[int(np.clip(round((c["y_mm"] + MARGIN_MM) * p["ppm"]), 0, h - 1)), int(np.clip(round((c["x_mm"] + MARGIN_MM) * p["ppm"]), 0, w - 1))]:
            c["in_band_veil"] = True                        # 邊框上的白霧裡（見 VEIL_TEXT）
            c["veil_texture"] = _texture_bound(p, c)        # 那裡看不出小白點是因為紋理太粗（換角度也一樣），不是太亮（grade 的收起來講法用）
        if plastic and c["kind"] in ("scratch-like line", "pressure mark / line"):
            c["through_plastic"] = True                     # 隔著評級盒的塑膠（見 PLASTIC_TEXT）
        if c["kind"] == "scratch-like line" and c.get("scale") != "coarse" and c["size_mm"] < SHORT_LINE_MM:
            c["short_line"] = True                          # 短短一條（見 SHORT_LINE_TEXT）
        if c["kind"] in ("scratch-like line", "pressure mark / line") and _hugs_outline(c):
            c["lit_edge"] = True                            # 貼著外緣、和那一邊平行的線：切邊（或評級盒的內框）被照到，不是卡面的傷
    if p["full_art"]:                                       # 滿版卡的「邊框帶」其實是閃膜圖案：那裡的白點、白邊是閃粉，不判（反光擋住的照舊算沒檢查）
        for c in cands:
            if c["zone"] == "border":
                c["foil_art"] = True
    cands, stains, unjudged = _finish(cands, p, glare)
    if strip is not None:
        ring_strip, *found = p["ring_strip"]
        ids = {c["id"] for c in cands}
        strip.update(ring_strip, **{k: {c["id"]: m for c, m in v if c.get("id") in ids} for k, v in zip(("marks", "whites"), found)})
    zones = {"glare": glare_zones, "findable": _findable(p, band, glare, expect), "corners": {c: ring_stats[c] for c in CORNERS},
             "edges": {s: ring_stats[s] for s in SIDES},
             "border_mm": {s: (frame[s][0] + frame[s][1] * (CARD_W_MM if s in ("top", "bottom") else CARD_H_MM) / 2
                               if frame[s] else None) for s in SIDES}}
    zones["glare_grid"] = _grid(glare, p).tolist()
    zones["texture_grid"] = _grid(texture, p).tolist()      # 只給背面模型的門檻（見 _texture_mask）
    return {"candidates": cands, "stains": stains, "unjudged": unjudged, "zones": zones,
            "summary": _summary(cands, stains, unjudged, glare_zones, p, frame)}


# ---------------------------------------------------------------- 你補報的傷：那一點附近有沒有東西、多大（第 20 輪 Q-052，detect 不用）

NEAR_MM = 0.6         # 離你點的地方 0.6 mm 內才算同一個（和 PAIR_TOL_MM 一樣）
NEAR_Z, NEAR_DE = 3.0, 4.0   # 比 detect 的界低（Z_LO 4、DE_WHITE 5、MIN_CONTRAST 6）：你已經說那裡有傷，要問的只是多大。
                      # 量測（22 面真實照片存好的 21–30 px/mm 圖，不含等成績的，離所有候選 1.5 mm 以上的空位置）：外緣 1086 個點 18.2% 會量到東西（4 和 5 是 8.7%），
                      # 邊框 1015 個點 4.8%（1.3%）；畫上去的 0.5 mm、1.5 mm 磨白（往白色混 10%、20%）530 個，量到 59–74%（46–64%），長度中位數 0.50–0.56、1.38–1.53
NEAR_MARKS = 3        # 旁邊 2 mm 見方裡清楚的塊有 3 塊以上：印刷的字（版權那一行一個字母 0.5–0.7 mm，2 mm 裡 3 個以上）


def near_maps(rgb, loc):
    """measure_near 要的圖：外緣的帶子（往白色偏多少、雜訊）和卡面的殘差，和 detect 同一套量法。一面算一次。"""
    p = _prep(rgb, loc)
    _residual(p)
    ppm = p["ppm"]
    g = _ring_geometry(loc, ppm)
    lab, d = _ring_sample(rgb, loc, g, ppm)
    blk, win = max(2, int(round(0.5 * ppm))), int(RUN_MM / 0.5) | 1
    rows, strip = (d >= REF_MM[0]) & (d <= REF_MM[1]), (d >= 0) & (d < STRIP_MM)
    ref = np.stack([_run_median(np.median(lab[rows, :, c], 0)[None], blk, win)[0] for c in range(3)], -1)
    w = _whiteness(lab, ref[None])
    res = w - _run_median(w, blk, win)
    sig = np.maximum(_lower_sigma(res, 4 * blk, 5), float(np.median(np.abs(res[rows])) * 1.4826))
    return dict(p, z=p["r"] / p["sigma"], ring=(g, d[strip], res[strip], sig[strip], (lab[..., 0] - ref[None, :, 0])[strip]))


def measure_near(m, x_mm, y_mm, rim, z=NEAR_Z, de=NEAR_DE):
    """(x_mm, y_mm) 附近 NEAR_MM 內用比 detect 低的界找最近的一塊，回傳它的外框和大小（_candidate 的欄位）；沒有高過雜訊的、
    或旁邊到處都是（印刷的字、圖案：BUSY_FULL、NEAR_MARKS）回傳 None = 大小不知道。rim：只看外緣的白（m["ring"]），其他看殘差。"""
    ppm = m["ppm"]
    if rim:
        g, d, res, sig, dL = m["ring"]
        n = len(g["x"])
        at = (np.argmin(np.hypot(g["x"] - x_mm, g["y"] - y_mm)) - n // 2 + np.arange(n)) % n       # 點的地方轉到帶子正中間
        hot = ((res > np.maximum(z * sig, de)) & (dL > -2.0))[:, at]
        k = int(round(GAP_MM * ppm)) | 1
        lb, _ = ndi.label(cv2.morphologyEx(hot.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)))
        lb *= hot
        far, least = np.abs(np.arange(n) - n // 2)[None] * g["step"] + np.zeros((len(d), 1)), MIN_WHITE_MM2
    else:
        cx, cy, half = (x_mm + MARGIN_MM) * ppm, (y_mm + MARGIN_MM) * ppm, 3 * ppm        # 四周 3 mm 的窗
        y0, x0 = max(int(cy - half), 0), max(int(cx - half), 0)
        sl = slice(y0, int(cy + half)), slice(x0, int(cx + half))
        lb, _ = ndi.label((np.abs(m["z"][sl]) > z) & (m["depth"][sl] >= EDGE_SAFE_MM), np.ones((3, 3)))
        yy, xx = np.mgrid[:lb.shape[0], :lb.shape[1]]
        far, least = np.hypot(yy + y0 - cy, xx + x0 - cx) / ppm, MIN_BLOB_MM2
    size = np.bincount(lb.ravel()) / ppm ** 2
    near = (lb > 0) & (far <= NEAR_MM) & (size[lb] >= least)
    if not near.any():
        return None
    j = lb[near][np.argmin(far[near])]
    rr, cc = np.nonzero(lb == j)
    if rim:
        q = at[cc]
        c = _candidate(None, None, None, g["x"][q] + d[rr] * g["nx"][q], g["y"][q] + d[rr] * g["ny"][q], size[j],
                       float(res[rr, q].mean()), float((res[rr, q] / sig[rr, q]).mean()), len(np.unique(cc)) * g["step"], float(d[rr].max() + 1 / ppm))
    else:
        r, half = m["r"][sl][rr, cc], BUSY_BOX_MM / 2 * ppm
        box = (np.abs(yy + y0 - cy) <= half) & (np.abs(xx + x0 - cx) <= half)
        clear = (np.abs(m["z"][sl]) > Z_LO) & (m["depth"][sl] >= EDGE_SAFE_MM) & box
        marks = np.bincount(ndi.label(clear, np.ones((3, 3)))[0].ravel())[1:] / ppm ** 2
        if (abs(r.mean()) < de or (clear & (lb != j)).sum() / box.sum() > BUSY_FULL or (marks >= MIN_BLOB_MM2).sum() >= NEAR_MARKS
                or far[rr, cc].max() > 3 - 1 / ppm):        # 一路伸到窗外的也是圖案
            return None
        xs, ys = (x0 + cc) / ppm - MARGIN_MM, (y0 + rr) / ppm - MARGIN_MM
        length, width = _shape(xs, ys)
        c = _candidate(None, None, None, xs, ys, size[j], float(r.mean()), float(m["z"][sl][rr, cc].mean()), length, width)
    return {k: c[k] for k in ("x_mm", "y_mm", "w_mm", "h_mm", "area_mm2", "size_mm", "width_mm", "contrast")}


def _grid(mask, p):
    """每 1 mm 一格的遮罩圖（兩張照片互補時用）：一格裡一半以上在遮罩裡才算。"""
    pad = int(round(MARGIN_MM * p["ppm"]))
    inner = mask[pad:mask.shape[0] - pad, pad:mask.shape[1] - pad].astype(np.float32)
    grid = (cv2.resize(inner, (int(CARD_W_MM), int(CARD_H_MM)), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    g, veil = p["ring_veil"]                                # 白霧裡、內帶的外緣判過了：最外圈 1.5 mm（scan 數「角有沒有判」的那一圈）不算反光格子
    for dd in np.arange(0.05, 1.5, 0.25):
        gx = np.floor(g["x"][veil] + dd * g["nx"][veil]).astype(int)
        gy = np.floor(g["y"][veil] + dd * g["ny"][veil]).astype(int)
        ok = (gx >= 0) & (gx < grid.shape[1]) & (gy >= 0) & (gy < grid.shape[0])
        grid[gy[ok], gx[ok]] = 0
    return grid


# ---------------------------------------------------------------- 同一面拍兩張

PAIR_TOL_MM = 0.6     # 兩張照片裡相距 0.6 mm 以內的候選算同一個（兩次定位各有 0.1–0.2 mm 的誤差）


def _turned(rgb_a, loc_a, rgb_b, loc_b):
    """第二張是不是把卡片轉了 180 度拍的：用 2 px/mm 的小圖比「直接疊」和「轉 180 度再疊」哪個比較像。"""
    a = cv2.cvtColor(card.rectify(rgb_a, loc_a, 2.0)[0], cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(card.rectify(rgb_b, loc_b, 2.0)[0], cv2.COLOR_RGB2GRAY)
    b = b[:a.shape[0], :a.shape[1]]
    a = a[:b.shape[0], :b.shape[1]]
    ncc = lambda u, v: float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
    return ncc(a, b[::-1, ::-1]) > ncc(a, b)


_TURN = {"top": "bottom", "bottom": "top", "left": "right", "right": "left",
         "TL": "BR", "BR": "TL", "TR": "BL", "BL": "TR"}


def _pair_zones(za, zb, turned):
    """兩張照片各自的角（或邊）統計合成一份：白邊用比較長的那一張；有一張判到就算有判到。"""
    out = {}
    for name, a in za.items():
        b = zb[_TURN[name] if turned else name]
        best = dict(a if a["whitened_mm"] >= b["whitened_mm"] else b)
        best["judged_fraction"] = max(a["judged_fraction"], b["judged_fraction"])
        best["outer_unjudged_fraction"] = min(a["outer_unjudged_fraction"], b["outer_unjudged_fraction"])
        out[name] = best
    return out


def _flip(c):
    """把轉 180 度拍的候選換回第一張的卡片座標。"""
    turn = _TURN
    c = dict(c, x_mm=CARD_W_MM - c["x_mm"], y_mm=CARD_H_MM - c["y_mm"])
    head, _, tail = c["where"].partition("-")
    c["where"] = turn.get(head, head) + ("-" + turn.get(tail, tail) if tail else "")
    c["id"] = "%s-%s-x%03d-y%03d" % (c["zone"], c["where"], round(c["x_mm"] * 10), round(c["y_mm"] * 10))
    return c


def _pair_findable(fa, fb):
    """第 9 輪 Q-015b：兩張照片的 findable 合成一份（以前沒有這一欄，grade 讀它時整次掃描失敗）。座標、比例照第一張（輸出的卡片座標是第一張的）。
    第 9 輪審查 R1-3：「超過上限、後面的沒有看」有一張超過就算：那一張超過上限沒看的小白點，另一張沒超過不代表它看過（可能只有那一張看得到），
    不能因為多拍一張就不講「其他的小白點沒有檢查」。capped（沒有列出來的個數）取兩張裡比較多的那一張：不會比單看任何一張講得少。"""
    return dict(fa, fine_capped=bool(fa.get("fine_capped") or fb.get("fine_capped")),
                capped=max(int(fa.get("capped", 0)), int(fb.get("capped", 0))))


def detect_pair(rgb_a, loc_a, rgb_b, loc_b, face=None):
    """同一面、不同光線角度拍的兩張照片一起判：痕跡只要在其中一張看得到就算（壓痕常常只在一個角度看得到）。

    第二張可以把卡片轉 180 度拍（自動判斷）。座標一律用第一張的卡片座標。
    回傳和 detect() 一樣的結構，每個候選多了 "shots"（在哪幾張看到："A"、"B"）；
    另有 "turned"（第二張有沒有轉 180 度）、"per_shot"（兩張各自的完整結果）。
    兩張都反光的地方才算「判不了」：summary["glare_percent"] 是兩張反光圖的交集。
    """
    ra, rb = detect(rgb_a, loc_a, face), detect(rgb_b, loc_b, face)
    turned = _turned(rgb_a, loc_a, rgb_b, loc_b)
    ga, gb = np.array(ra["zones"]["glare_grid"], bool), np.array(rb["zones"]["glare_grid"], bool)
    gb = gb[::-1, ::-1] if turned else gb
    out = {"turned": turned, "per_shot": {"A": ra, "B": rb}}
    for key in ("candidates", "stains", "unjudged"):
        items = [dict(c, shots=["A"]) for c in ra[key]]
        items += [dict(_flip(c) if turned else c, shots=["B"]) for c in rb[key]]
        items.sort(key=lambda c: -c["score"])
        kept = []
        for c in items:
            same = [k for k in kept if same_place(c, k, PAIR_TOL_MM)]
            if same:
                same[0]["shots"] = sorted(set(same[0]["shots"] + c["shots"]))
            else:
                kept.append(c)
        out[key] = kept
    cell = lambda c, g: bool(g[int(np.clip(c["y_mm"], 0, g.shape[0] - 1)), int(np.clip(c["x_mm"], 0, g.shape[1] - 1))])
    # 在一張的反光區裡、另一張同一個位置沒有反光也沒看到東西：那是反光顆粒，不留
    out["unjudged"] = [c for c in out["unjudged"] if cell(c, ga) and cell(c, gb)]
    both = ga[:gb.shape[0], :gb.shape[1]] & gb[:ga.shape[0], :ga.shape[1]]
    n_d, n_s = len(out["candidates"]), len(out["stains"])
    verdict = ("找到 %d 處傷痕" % n_d if n_d else "兩張照片都沒有找到傷痕") + (
        "，另有 %d 處疑似污漬或小凹點要清潔後重拍再判" % n_s if n_s else "")
    ta, tb = np.array(ra["zones"]["texture_grid"], bool), np.array(rb["zones"]["texture_grid"], bool)
    tb = tb[::-1, ::-1] if turned else tb
    out["zones"] = {"glare_grid": both.astype(np.uint8).tolist(), "texture_grid": (ta & tb).astype(np.uint8).tolist(),
                    "corners": _pair_zones(ra["zones"]["corners"], rb["zones"]["corners"], turned),
                    "edges": _pair_zones(ra["zones"]["edges"], rb["zones"]["edges"], turned), "border_mm": ra["zones"]["border_mm"],
                    "glare": ra["zones"]["glare"], "findable": _pair_findable(ra["zones"]["findable"], rb["zones"]["findable"])}
    out["summary"] = {"verdict": verdict, "n_damage": n_d, "n_stain": sum(c["class"] == "stain" for c in out["stains"]),
                      "n_unsure": sum(c["class"] == "unsure" for c in out["stains"]),
                      "n_unjudged_in_glare": len(out["unjudged"]), "glare_percent": 100.0 * float(both.mean()),
                      "px_per_mm": ra["summary"]["px_per_mm"], "notes": ra["summary"]["notes"][:1],
                      "full_art": ra["summary"].get("full_art", False)}
    return out
