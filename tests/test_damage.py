"""傷痕偵測：小張的合成卡片。乾淨的卡不該報傷痕；畫上去的角磨白要在對的角找到、大小差不多；結果每次都一樣。"""
import cv2
import numpy as np
import pytest

import synth
from tcg_grader import card, damage

PPM = 24.0
SCENE = (2900, 2300)        # 卡片 2130 × 1525 px，四周留夠（synth.render 會把卡片中心隨機移動約 100 px）


def make(wear=None, speck=None, seed=3, bg=None, shadow=None, ops=(), blur=1.0, wear_mm=(0.0, 0.3), ppm=PPM, scene=SCENE):
    """wear = (角, 沿著邊的長度 mm)：在卡片貼圖的那個角畫一圈白邊，離切邊 wear_mm（預設 0–0.3 mm）。speck = (x_mm, y_mm, 直徑 mm) 白點。

    bg = 背景的灰階亮度 0–1（預設是深色 0.05），或整張背景圖（SCENE 大小的 RGB）。shadow = (深度, 邊界寬 mm)：一道邊界清楚的陰影斜斜蓋過卡片。
    ops = 畫完磨白、白點以後再對貼圖做的事（每個是 tex, rng → tex），例如加白霧反光。blur = 照片的模糊（px）。
    """
    rng = np.random.default_rng(seed)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.BACK, rng)
    t = synth.TEX_PPM
    if shadow:
        tex = synth.add_shadow(tex, depth=shadow[0], ramp_mm=shadow[1])
    if wear:
        name, length = wear
        depth = cv2.distanceTransform((al > 0.5).astype(np.uint8), cv2.DIST_L2, 5) / t
        yy, xx = np.mgrid[:tex.shape[0], :tex.shape[1]] / float(t)
        tip = 3.0 * (1 - 0.7071)
        cx, cy = {"TL": (tip, tip), "TR": (63 - tip, tip), "BR": (63 - tip, 88 - tip), "BL": (tip, 88 - tip)}[name]
        tex[(depth >= wear_mm[0]) & (depth < wear_mm[1]) & (np.hypot(xx - cx, yy - cy) < length / 2)] = (0.92, 0.92, 0.90)
    if speck:
        cv2.circle(tex, (int(speck[0] * t), int(speck[1] * t)), max(1, int(speck[2] * t / 2)), (0.92, 0.92, 0.90), -1)
    for op in ops:
        tex = op(tex, rng)
    back = bg if isinstance(bg, np.ndarray) or bg is None else np.full(scene + (3,), bg, np.float32)
    img = synth.render(tex, al, rng, scene=scene, ppm=ppm, rot_deg=2.0, persp=0.005, blur=blur, noise=0.008, bg=back)
    return img, card.locate(img)


@pytest.fixture(scope="module")
def clean():
    img, loc = make()
    return img, loc, damage.detect(img, loc)


def test_clean_card_has_no_damage(clean):
    res = clean[2]
    assert len(res["candidates"]) == 0, [c["id"] for c in res["candidates"]]
    assert len(res["stains"]) <= 1
    assert all(z["whitened_mm"] == 0 for z in res["zones"]["corners"].values())
    assert "沒有找到" in res["summary"]["verdict"]


def test_result_shape(clean):
    res = clean[2]
    assert set(res) == {"candidates", "stains", "unjudged", "zones", "summary"}
    assert set(res["zones"]["corners"]) == set(damage.CORNERS)
    assert np.array(res["zones"]["glare_grid"]).shape == (88, 63)
    for side, w in res["zones"]["border_mm"].items():
        assert abs(w - 3.0) < 0.3, (side, w)


@pytest.mark.parametrize("corner", ["TL", "BR"])
def test_corner_whitening_found_at_right_corner(corner):
    img, loc = make(wear=(corner, 2.0))
    res = damage.detect(img, loc)
    top = res["candidates"][0]
    assert top["zone"] == "corner" and top["where"] == corner and top["kind"] == "whitening"
    assert top["class"] == "damage" and top["print_expected"] == 0 and not top["glare"]
    assert abs(top["size_mm"] - 2.0) < 0.6, top["size_mm"]          # 畫了 2.0 mm 長
    assert res["zones"]["corners"][corner]["whitened_mm"] > 1.2
    others = [c for c in damage.CORNERS if c != corner]
    assert all(res["zones"]["corners"][c]["whitened_mm"] == 0 for c in others)
    for key in ("id", "x_mm", "y_mm", "w_mm", "h_mm", "anomaly_strength", "score", "strength", "size_mm",
                "contrast", "confidence", "area_mm2"):
        assert key in top


def test_border_speck_is_listed_separately_not_as_damage():
    img, loc = make(speck=(30.0, 1.5, 0.4))
    res = damage.detect(img, loc)
    hits = [c for c in res["stains"] if abs(c["x_mm"] - 30.0) < 0.5 and abs(c["y_mm"] - 1.5) < 0.5]
    assert len(hits) == 1 and hits[0]["class"] == "unsure" and hits[0]["zone"] == "border"
    assert abs(hits[0]["size_mm"] - 0.4) < 0.25
    assert not any(abs(c["x_mm"] - 30.0) < 0.5 and abs(c["y_mm"] - 1.5) < 0.5 for c in res["candidates"])
    assert "清潔後重拍" in res["summary"]["verdict"]


def test_deterministic(clean):
    img, loc, res = clean
    again = damage.detect(img, loc)
    assert again == res


def test_two_shots_count_a_mark_seen_in_either():
    a_img, a_loc = make(wear=("TL", 2.0))
    b_img, b_loc = make()                                           # 同一張卡（同一個種子），沒有畫磨白
    b_img = np.ascontiguousarray(b_img[::-1, ::-1])                 # 第二張把卡片轉 180 度拍
    b_loc = card.locate(b_img)
    res = damage.detect_pair(b_img, b_loc, a_img, a_loc)            # 以乾淨的那張當第一張
    assert res["turned"]
    top = res["candidates"][0]
    assert top["where"] == "BR" and top["shots"] == ["B"]           # 第二張的左上角 = 第一張的右下角
    assert top["x_mm"] > 58 and top["y_mm"] > 83


def test_corner_whitening_on_a_light_background():
    """淺灰背景：外緣那一圈是邊框色和背景色的混合，本來整圈都不判（磨白的角一個都找不到，還說沒問題）。"""
    img, loc = make(wear=("TL", 2.0), bg=0.6)
    res = damage.detect(img, loc)
    top = res["candidates"][0]
    assert top["zone"] == "corner" and top["where"] == "TL" and top["kind"] == "whitening"
    assert res["zones"]["corners"]["TL"]["whitened_mm"] > 1.2
    assert all(z["outer_unjudged_fraction"] < 0.5 for z in res["zones"]["corners"].values())
    img, loc = make(bg=0.6)                                         # 同一個背景、沒有磨白：不能報
    res = damage.detect(img, loc)
    assert not res["candidates"], [c["id"] for c in res["candidates"]]
    assert all(z["whitened_mm"] == 0 for z in res["zones"]["corners"].values())


def test_white_background_is_reported_as_not_checked():
    """白紙背景：白邊和背景同一個顏色，分不開。要說「沒檢查」，不能說 0.0 mm。"""
    img, loc = make(wear=("TL", 2.0), bg=0.93)
    res = damage.detect(img, loc)
    assert res["zones"]["corners"]["TL"]["outer_unjudged_fraction"] > 0.5
    assert res["zones"]["edges"]["top"]["outer_unjudged_fraction"] > 0.5


def test_shadow_boundary_is_not_a_pressure_mark():
    img, loc = make(shadow=(0.4, 0.5))
    res = damage.detect(img, loc)
    marks = [c["id"] for c in res["candidates"] + res["stains"] if c.get("scale") == "coarse"]
    assert not marks, marks
    assert any("陰影" in n for n in res["summary"]["notes"])


def test_pair_zones_take_the_better_shot():
    z = lambda w, j, o: {"whitened_mm": w, "judged_fraction": j, "outer_unjudged_fraction": o}
    a = {"TL": z(0.0, 0.07, 0.0), "TR": z(1.0, 1.0, 0.0), "BR": z(0.0, 1.0, 1.0), "BL": z(0.0, 1.0, 0.0)}
    b = {"TL": z(0.0, 1.0, 0.2), "TR": z(0.0, 1.0, 0.0), "BR": z(2.5, 1.0, 0.0), "BL": z(0.0, 0.0, 0.0)}
    out = damage._pair_zones(a, b, turned=True)                     # 第二張轉了 180 度：它的 BR 是第一張的 TL
    assert out["TL"]["whitened_mm"] == 2.5 and out["TL"]["judged_fraction"] == 1.0
    assert out["BR"]["outer_unjudged_fraction"] == 0.2 and out["TR"]["judged_fraction"] == 1.0


def test_same_place_needs_similar_size():
    c = lambda x, y, w, h: {"x_mm": x, "y_mm": y, "w_mm": w, "h_mm": h}
    assert damage.same_place(c(10, 1, 1.0, 0.3), c(10.4, 1.1, 0.8, 0.3), 0.6)
    assert not damage.same_place(c(31, 0.1, 40.0, 0.2), c(32, 0.6, 3.6, 0.4), 0.6)   # 整條白邊 vs 指甲壓痕


# ---------------------------------------------------------------- 第 5 輪：反光裡的角、白桌面、外緣的小白點、反光旁的假痕跡

VEIL_TL = lambda tex, rng: synth.add_veil(tex, 4.0, 4.0, sigma_mm=6.0, amount=0.45)   # 左上角整片白霧


def test_corner_wear_inside_a_smooth_glare_is_still_judged():
    """白霧反光蓋住左上角：磨白的白在最外圈、白霧是一整片慢慢變亮。以前整個角算「反光裡，判不了」，一個候選都沒有。"""
    img, loc = make(wear=("TL", 2.0), ops=(VEIL_TL,))
    res = damage.detect(img, loc)
    tl = res["zones"]["corners"]["TL"]
    assert any("邊框反光" in z["text"] for z in res["zones"]["glare"])   # 合成的白霧真的被當成反光
    assert tl["judged_fraction"] > 0.5 and tl["whitened_mm"] > 0.4, tl
    assert tl["veil_fraction"] > 0.5, tl                         # 這個角在白霧裡
    hit = [c for c in res["candidates"] if c["where"] == "TL" and c["kind"] == "whitening"]
    assert hit and hit[0]["score"] >= 3.0 and not hit[0]["glare"], [c["id"] for c in res["candidates"]]
    grid = np.array(res["zones"]["glare_grid"])
    assert grid[0, 2] == 0 and grid[2, 0] == 0                   # 外緣那一圈判過了，不算反光格子


def test_smooth_glare_alone_is_not_corner_wear():
    img, loc = make(ops=(VEIL_TL,))
    res = damage.detect(img, loc)
    assert any("邊框反光" in z["text"] for z in res["zones"]["glare"])
    assert not [c for c in res["candidates"] if c["zone"] in ("corner", "edge")], [c["id"] for c in res["candidates"]]
    assert res["zones"]["corners"]["TL"]["whitened_mm"] == 0


def test_glitter_next_to_the_rim_is_not_edge_wear():
    """反光顆粒一路撒到外緣：最外圈的亮點和往內 1 mm 的亮點一樣多，不是磨白（NEW 背面上邊 25.6 mm 的假白邊）。"""
    glit = lambda tex, rng: synth.add_glitter(tex, 20.0, 0.0, 32.0, 2.8, rng, per_mm2=4.0)
    img, loc = make(ops=(glit,))
    res = damage.detect(img, loc)
    rim = [c["id"] for c in res["candidates"] if c["zone"] in ("corner", "edge") and 19 < c["x_mm"] < 33]
    assert not rim, rim


def test_light_table_is_not_judged_and_never_reported():
    """白桌面：背景和白邊一樣白，最外圈分不開：不能報白邊，而且要寫「沒檢查」（沒找到不代表檢查過）。
    第 5 輪試過「看藍色邊框比前後提早結束」，真實照片上沒有一次用得到（唯一的白桌面照片 APP 是糊的），已經拿掉。"""
    img, loc = make(bg=0.93)
    res = damage.detect(img, loc)
    assert not [c for c in res["candidates"] if c["zone"] in ("corner", "edge")]
    assert all(z["outer_unjudged_fraction"] > 0.5 for z in res["zones"]["corners"].values())


def test_rim_dot_on_the_cut_edge_is_a_nick():
    """外緣上一個孤立的小圓點、碰到切邊（Umbreon 背面左下，卡主 2026-12-19 確認是真的小缺口）：傷痕，種類是小缺口。
    說明文字要誠實寫：切邊上的灰塵看起來也一樣，吹掉再拍就能確定。"""
    # blur 2 px：切邊的過渡寬 0.22 mm，和真實照片量到的 0.12–0.21 mm 同一個量級（預設的 1 px 太銳利，白點最外面停在輪廓內 0.03 mm）
    img, loc = make(speck=(5.0, 87.85, 0.45), blur=2.0)
    res = damage.detect(img, loc)
    near = lambda c: abs(c["x_mm"] - 5.0) < 0.8 and abs(c["y_mm"] - 87.8) < 0.8
    assert not [c for c in res["stains"] if near(c)], [c["id"] for c in res["stains"]]
    hit = [c for c in res["candidates"] if near(c)]
    assert len(hit) == 1 and hit[0]["class"] == "damage" and hit[0]["kind"] == "edge nick" and hit[0].get("rim_speck")
    assert hit[0]["depth_mm"][0] <= damage.RIM_ON_EDGE_MM and "灰塵" in hit[0]["class_text"]


def test_rim_dot_half_a_mm_inside_the_edge_stays_unsure():
    img, loc = make(speck=(5.0, 87.5, 0.45), blur=2.0)               # 中心離切邊 0.5 mm：沒有碰到切邊
    res = damage.detect(img, loc)
    near = lambda c: abs(c["x_mm"] - 5.0) < 0.8 and abs(c["y_mm"] - 87.5) < 0.8
    assert not [c for c in res["candidates"] if near(c)], [(c["id"], c["kind"]) for c in res["candidates"]]
    hit = [c for c in res["stains"] if near(c)]
    assert hit and all(c["class"] == "unsure" for c in hit), [(c["id"], c["kind"]) for c in res["stains"]]


def test_elongated_rim_wear_stays_damage():
    img, loc = make(wear=("BR", 1.2))                               # 短短一段沿著角的磨白（1.2 mm）：還是傷
    res = damage.detect(img, loc)
    hit = [c for c in res["candidates"] if c["where"] == "BR" and c["kind"] == "whitening"]
    assert hit and hit[0]["class"] == "damage" and not hit[0].get("rim_speck"), [c["id"] for c in res["candidates"]]


def test_broad_bright_patch_on_the_border_is_not_a_pressure_line():
    """邊框上一塊 2 mm 寬、4 mm 長的亮斑（光線不均）：不是壓痕（NEW 背面左邊 61.7 mm、正面右邊 46.0 mm 的假壓痕）。"""
    patch = lambda tex, rng: synth.add_band(tex, 0.4, 58.0, 2.6, 62.0, gain=1.10)
    img, loc = make(ops=(patch,))
    res = damage.detect(img, loc)
    lines = [c["id"] for c in res["candidates"] if c["kind"] == "pressure mark / line"]
    assert not lines, lines


def test_narrow_line_on_the_border_is_still_a_pressure_line():
    line = lambda tex, rng: synth.add_band(tex, 0.9, 55.0, 1.2, 60.0, gain=1.25, soft_mm=0.05)
    img, loc = make(ops=(line,))
    res = damage.detect(img, loc)
    lines = [c for c in res["candidates"] if c["kind"] in ("pressure mark / line", "scratch-like line") and 54 < c["y_mm"] < 61]
    assert lines and lines[0]["class"] == "damage", [c["id"] for c in res["candidates"] + res["stains"]]


# ---------------------------------------------------------------- 第 5 輪：圓角輪廓（card._corner_curve）

def test_convex_radius_removes_inward_spikes_only():
    ang = np.deg2rad(np.arange(-15, 106, 5))
    r = np.full(len(ang), 3.0)
    r[[7, 8, 12]] = [2.1, 2.3, 2.0]                                  # 閃膜亮點讓三條射線停在卡內 0.7–1 mm
    out = card._convex_radius(np.deg2rad(np.arange(0, 91, 5)), ang, r)
    assert np.all(np.abs(out - 3.0) < 0.03), out.round(2)                # 凸包的弦比圓弧最多凹 3(1 − cos 7.5°) = 0.026 mm
    r = np.full(len(ang), 3.0)
    r[10] = 3.3                                                      # 往外的點不動
    out = card._convex_radius(ang, ang, r)
    assert abs(out[10] - 3.3) < 1e-6 and np.all(out >= r - 1e-6)


def test_holo_corner_outline_is_smooth_and_corners_do_not_move():
    """全像閃膜正面（滿版、沒有單色邊框）：角的輪廓不該有往內的尖刺；四個角的位置和置中不受影響。"""
    rng = np.random.default_rng(5)                                  # 深色閃膜邊框、密密麻麻的亮點（舊的定位在這張合成圖上四個角往內凹 0.43–1.0 mm）
    tex, al, truth = synth.make_texture([3.0, 3.0, 3.0, 3.0], dict(synth.FRONT, border=(0.25, 0.22, 0.25)), rng)
    tex = synth.add_sparkle(tex, truth, rng, cover=0.3, specks=8000)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008)
    loc = card.locate(img)
    for name, cc in loc["corner_curve"].items():
        r = np.array(cc["radius_mm"])
        dip = np.median(np.c_[r[:-2], r[2:]], 1) - r[1:-1]          # 比兩旁的射線往內凹多少
        assert dip.max() < 0.15, (name, r.round(2))
        assert np.all(r >= np.array(cc.get("radius_raw_mm", r)) - 1e-9)    # 只會往外撐，不會往內縮


def test_a_candidate_in_glare_never_knocks_out_a_judged_one():
    # NEW 背面右上角：白霧裡判得了的磨白 3.3，細尺度在同一個位置看到一條「線」6.0，但那條線在反光區裡。
    # 判得了的要留下；以前照分數排，線先進來，磨白被當成重複丟掉，角就變成沒有候選
    from tcg_grader import damage
    ppm = 10.0
    glare = np.zeros((int((63 + 2 * damage.MARGIN_MM) * ppm), int((88 + 2 * damage.MARGIN_MM) * ppm)), bool).T
    line = dict(damage._candidate("border", "top", "pressure mark / line", np.array([60.0, 62.0]), np.array([1.0, 1.2]), 0.4, 5.0, 6.0, 2.0, 0.2),
                anomaly_strength=6.0)
    white = dict(damage._candidate("corner", "TR", "whitening", np.array([61.5, 62.5]), np.array([0.5, 1.5]), 0.3, 5.0, 3.3, 1.0, 0.3),
                 anomaly_strength=3.3, in_veil=True)
    ix, iy = int(round((61.0 + damage.MARGIN_MM) * ppm)), int(round((1.1 + damage.MARGIN_MM) * ppm))
    glare[max(iy - 30, 0):iy + 30, ix - 30:ix + 30] = True                  # 兩個都在反光的那一片裡；磨白是在白霧裡換一套比法判的（in_veil）
    seen, stains, unjudged = damage._finish([line, white], {"ppm": ppm}, glare)
    assert [c["kind"] for c in seen] == ["whitening"] and [c["kind"] for c in unjudged] == []


def test_only_a_strong_isolated_rim_dot_becomes_unsure():
    # 孤立的小圓點：分數到 3（Umbreon 背面左下 6.47）才改列「分不出來」；弱的（OLD 背面右邊 76.7 mm 的真缺口 2.11）照樣是很弱的傷痕候選
    from tcg_grader import damage
    ppm = 10.0
    glare = np.zeros((int((88 + 2 * damage.MARGIN_MM) * ppm), int((63 + 2 * damage.MARGIN_MM) * ppm)), bool)
    mk = lambda x, a: dict(damage._candidate("edge", "right", "whitening", np.array([x - 0.15, x + 0.15]), np.array([76.6, 76.8]),
                                             0.05, 5.0, a, 0.3, 0.3), anomaly_strength=a, rim_speck=True)
    seen, stains, _ = damage._finish([mk(63.0, 2.11)], {"ppm": ppm}, glare)
    assert [(c["kind"], c["class"]) for c in seen] == [("whitening", "damage")] and not seen[0].get("rim_speck") and not stains
    seen, stains, _ = damage._finish([mk(63.0, 6.47)], {"ppm": ppm}, glare)
    assert not seen and [(c["kind"], c["class"], c["rim_speck"]) for c in stains] == [("white speck", "unsure", True)]
    assert "灰塵" in stains[0]["class_text"]


def test_a_one_pixel_lit_cut_edge_is_not_wear():
    # UMB2 背面右邊：切邊上一路亮著的一條線（只有一兩個像素厚），以前報成 5.83、3.73 的白邊。0.3 mm 深的磨白照樣是傷（上一個測試）
    t = synth.TEX_PPM
    def lit(tex, rng):
        tex[int(8 * t):int(13 * t), int(62.975 * t):int(63 * t)] = (0.95, 0.95, 0.93)
        return tex
    img, loc = make(ops=(lit,))
    res = damage.detect(img, loc)
    near = lambda c: c["zone"] in ("edge", "corner") and c["x_mm"] > 60 and 7 < c["y_mm"] < 14
    assert not [c["id"] for c in res["candidates"] + res["stains"] if near(c)]
    hit = [c for c in res["unjudged"] if near(c)]
    assert hit and all(c["lit_edge"] for c in hit)


def ART_TOP_RIGHT(tex, rng):
    """上邊、右邊最外 3 mm 印滿 2 mm 一格的亂色（滿版卡的圖案一路印到切邊）。"""
    t = synth.TEX_PPM
    H, W = tex.shape[:2]
    out, k = tex.copy(), int(2 * t)
    for y0 in range(0, H, k):
        for x0 in range(0, W, k):
            if y0 < 3 * t or x0 + k > W - 3 * t:
                out[y0:y0 + k, x0:x0 + k] = rng.uniform(0.1, 0.9, 3)
    return out


def VEIL_SIDES(*sides, amount=0.75, sigma=4.0):
    """白霧反光蓋住整條邊（從切邊往內慢慢變淡）：真實照片上 NEW、APP 背面上邊那種，只是蓋兩條邊。"""
    def op(tex, rng):
        t = synth.TEX_PPM
        H, W = tex.shape[:2]
        y, x = np.mgrid[:H, :W].astype(np.float32) / t
        d = {"top": y, "bottom": 88.0 - y, "left": x, "right": 63.0 - x}
        a = np.zeros((H, W), np.float32)
        for s in sides:
            a = np.maximum(a, amount * np.exp(-d[s] ** 2 / (2 * sigma ** 2)))
        return tex * (1 - a[..., None]) + np.array([0.96, 0.96, 0.97], np.float32) * a[..., None]
    return op


def test_a_framed_card_with_glare_on_two_sides_is_not_full_art():
    # 有印刷框的卡，兩條邊被白霧蓋住、只找到 2 條印刷框：不是滿版卡（真實照片上同樣的白霧讓 7 張有框的背面只找到 1–2 條，
    # out/build/wf5b/repair/frame_probe.txt）。以前判成滿版卡，邊框帶的白點、白邊全部當成閃粉不判，正面置中也會說「還不支援」
    img, loc = make(ops=(VEIL_SIDES("top", "right"),))
    p = damage._prep(img, loc)
    frame = damage._frame(p, loc)
    assert frame["top"] is None and frame["right"] is None and frame["bottom"] and frame["left"]   # 合成的白霧真的擋住了兩條印刷框
    res = damage.detect(img, loc)
    assert res["summary"]["full_art"] is False


def test_full_art_border_band_is_not_judged_as_a_single_colour_border(monkeypatch):
    # UMB1 正面（滿版閃卡）：只在下邊、左邊找到「印刷框」（是圖案裡的線），那一圈的白點是閃粉，不能報成白邊／白點
    # 第 5b 輪：找不到印刷框的上邊、右邊，最外圈也不是邊框的顏色（滿版卡的圖案一路印到切邊）；只少兩條線、外圈還是邊框色的見下一個測試
    real = damage._frame
    monkeypatch.setattr(damage, "_frame", lambda p, loc: dict(real(p, loc), top=None, right=None))
    img, loc = make(speck=(30.0, 86.6, 0.4), ops=(ART_TOP_RIGHT,))
    res = damage.detect(img, loc)
    near = lambda c: abs(c["x_mm"] - 30.0) < 1 and abs(c["y_mm"] - 86.6) < 1
    assert not [c["id"] for c in res["candidates"] + res["stains"] if near(c)]
    assert any(c.get("foil_art") for c in res["unjudged"] if near(c))
    assert any("滿版卡" in n for n in res["summary"]["notes"])
    monkeypatch.setattr(damage, "_frame", real)                   # 有邊框的卡：同一個白點照樣列出來
    res = damage.detect(img, loc)
    assert [c["id"] for c in res["candidates"] + res["stains"] if near(c)]


def test_a_strong_rim_dot_is_a_nick_only_when_it_touches_the_cut_edge():
    # 外緣孤立小圓點、分數到 3：最外面碰到量到的輪廓（depth_mm 的最小值 ≤ RIM_ON_EDGE_MM）= 小缺口（傷）；沒碰到 = 分不出來
    from tcg_grader import damage
    ppm = 10.0
    glare = np.zeros((int((88 + 2 * damage.MARGIN_MM) * ppm), int((63 + 2 * damage.MARGIN_MM) * ppm)), bool)
    mk = lambda depth: dict(damage._candidate("corner", "BL", "whitening", np.array([3.85, 4.15]), np.array([87.7, 88.0]),
                                              0.05, 5.0, 6.47, 0.6, 0.4), anomaly_strength=6.47, rim_speck=True, depth_mm=depth)
    seen, stains, _ = damage._finish([mk([-0.144, 0.396])], {"ppm": ppm}, glare)
    assert [(c["kind"], c["class"]) for c in seen] == [("edge nick", "damage")] and not stains
    seen, stains, _ = damage._finish([mk([0.062, 0.261])], {"ppm": ppm}, glare)
    assert not seen and [(c["kind"], c["class"]) for c in stains] == [("white speck", "unsure")]


def test_nick_text_hedges_before_saying_paper_core():
    # 第 5c 輪：切邊小缺口的說明要先講「可能只是灰塵」，再講露出紙芯（不能一開頭就斷定）
    from tcg_grader import damage
    t = damage.NICK_TEXT
    assert "灰塵" in t and "紙芯" in t and t.index("灰塵") < t.index("紙芯")


def test_need_de_says_how_faint_a_whitening_this_photo_could_show():
    """第 7 輪（E2）：每個角記下「最外圈要比同一邊白多少才會被判成白邊」（need_de，ΔE）。深色背景只要 DE_WHITE；
    淺色、有花紋的背景（木紋那種亮暗條紋）會把門檻拉到卡主確認過最淡的磨白（13.1 ΔE）以上：那裡什麼都沒找到不能當成沒有磨白。"""
    from tcg_grader import grade
    img, loc = make()
    z = damage.detect(img, loc)["zones"]
    assert all(st["need_de"] is not None and st["need_de"] <= grade.FAINT_DE for st in z["corners"].values())
    assert grade.unchecked({"zones": z, "px_per_mm": loc["px_per_mm"]}) == []
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:SCENE[0], :SCENE[1]]
    g = 0.62 + 0.15 * np.sin(xx / 7.0 + 3 * np.sin(yy / 40.0)) + 0.05 * rng.standard_normal(SCENE)
    busy = np.clip(np.stack([g, g * 0.85, g * 0.6], -1), 0, 1).astype(np.float32)
    rng = np.random.default_rng(3)
    tex, al, _ = synth.make_texture([3.0] * 4, synth.BACK, rng)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008, bg=busy)
    loc = card.locate(img)
    z = damage.detect(img, loc)["zones"]
    assert all(st["need_de"] > grade.FAINT_DE and st["whitened_mm"] == 0 for st in z["corners"].values())
    faint = [u for u in grade.unchecked({"zones": z, "px_per_mm": loc["px_per_mm"]}) if u["where"] in damage.CORNERS]
    assert [u["why"] for u in faint] == ["faint"] * 4 and "判不了有沒有磨白" in faint[0]["text"]


# ---------------------------------------------------------------- 第 7d 輪：淺色有花紋的桌面上，最外圈裡面那一帶（內帶）

def TAN(seed=1, scene=SCENE):
    """淺色、有亮暗條紋的桌面（和上一個測試的背景一樣）：最外圈的判法在這上面整圈都看不出淡的磨白。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:scene[0], :scene[1]]
    g = 0.62 + 0.15 * np.sin(xx / 7.0 + 3 * np.sin(yy / 40.0)) + 0.05 * rng.standard_normal(scene)
    return np.clip(np.stack([g, g * 0.85, g * 0.6], -1), 0, 1).astype(np.float32)


def test_whitening_just_inside_the_edge_is_found_on_a_light_textured_table():
    """c886 背面（超廣角、淺色木紋桌面）：左上、右上角的磨白在離切邊 0.05–0.4 mm 那一帶，最外圈的判法整圈都擋掉了。
    內帶直接和邊框色比，要找得到，而且是角的磨白（以前這裡只剩邊框上一條「刮痕」）；深色背景照樣找得到；
    統計裡最外圈的 need_de、outer_unjudged_fraction 意思不變（和沒畫的同一張一樣）。
    （畫到 0.4 mm 的話合成圖上邊框的判法本來就當成刮痕抓到，測不出內帶，所以畫 0.15–0.3 mm、沿著角 3 mm。）"""
    from tcg_grader import grade
    img, loc = make(wear=("TL", 3.0), wear_mm=(0.15, 0.3), bg=TAN())
    res = damage.detect(img, loc)
    hit = [c for c in res["candidates"] if c["where"] == "TL" and c["kind"] == "whitening"]
    assert hit and hit[0]["inner"] and hit[0]["score"] >= 3.0 and not hit[0]["glare"], [c["id"] for c in res["candidates"]]
    assert not [c["id"] for c in res["candidates"] if c.get("inner") and c["where"] != "TL"]
    tl = res["zones"]["corners"]["TL"]
    assert tl["inner_judged_fraction"] > 0.5 and tl["inner_from_mm"] < 0.15 and tl["need_de_inner"] < grade.FAINT_DE
    clean = damage.detect(*make(bg=TAN()))["zones"]["corners"]["TL"]
    assert tl["need_de"] == pytest.approx(clean["need_de"], rel=0.1) and tl["need_de"] > grade.FAINT_DE   # 最外圈照樣看不出淡的磨白
    assert tl["outer_unjudged_fraction"] == pytest.approx(clean["outer_unjudged_fraction"], abs=0.05)
    img, loc = make(wear=("TL", 3.0), wear_mm=(0.15, 0.3))                         # 深色背景：照舊找得到
    assert [c for c in damage.detect(img, loc)["candidates"] if c["where"] == "TL" and c["kind"] == "whitening"]


def test_a_clean_card_on_a_light_textured_table_has_no_inner_whitening_and_is_not_called_clean():
    """乾淨的卡放在淺色有花紋的桌面：桌面滲進最外幾排的顏色（混色）不是磨白，角上什麼都不能報，而且四個角都要寫沒看清楚。
    （左邊卡外那一點亮條紋 0.3 mm 寬，在這一輪以前最外圈的判法就會報，不是內帶的事，這裡不管。）"""
    from tcg_grader import grade
    for blur in (1.0, 2.0):                                                        # 2 px：背景滲得比較深，混色本身不能當成磨白
        img, loc = make(bg=TAN(), blur=blur)
        res = damage.detect(img, loc)
        assert not [c["id"] for c in res["candidates"] + res["stains"] + res["unjudged"] if c["zone"] == "corner" or c.get("inner")], blur
        assert all(st["whitened_mm"] == 0 for st in res["zones"]["corners"].values())
        out = grade.unchecked({"zones": res["zones"], "px_per_mm": loc["px_per_mm"], "candidates": res["candidates"]})
        assert sorted(u["where"] for u in out if u["where"] in damage.CORNERS) == sorted(damage.CORNERS)   # 最外圈沒判到：不能說沒有


def test_whitening_on_the_cut_does_not_push_the_judged_depth_inward():
    """背景滲多深是從照片上量的：卡片自己的磨白（比邊框白，也比桌面白）不能算成背景（以前 5% 的周長畫上磨白，量到的深度 0.151 → 0.309 mm）。"""
    def worn(tex, rng):
        t = synth.TEX_PPM
        tex[:int(0.3 * t), int(10 * t):int(30 * t)] = (0.92, 0.92, 0.90)                # 上邊 10–30 mm 整段最外 0.3 mm 磨白
        return tex
    clean = damage.detect(*make(bg=TAN()))["zones"]["edges"]["top"]
    top = damage.detect(*make(bg=TAN(), ops=(worn,)))["zones"]["edges"]["top"]
    assert clean["inner_from_mm"] is not None and top["inner_from_mm"] is not None
    assert top["inner_from_mm"] <= clean["inner_from_mm"] + 1.5 / PPM


# 內帶的每一條規則（第 7d 輪）。合成圖：藍框（0.12, 0.25, 0.62）的背面放在 TAN 桌面上
BLUE, TABLE = np.array((0.12, 0.25, 0.62), np.float32), np.array((0.62, 0.53, 0.37), np.float32)


def _paint(color, d_mm, x_mm):
    """上邊離切邊 d_mm（從, 到）、x_mm（從, 到）那一塊塗成 color。"""
    def op(tex, rng):
        t = synth.TEX_PPM
        tex[int(d_mm[0] * t):int(d_mm[1] * t), int(x_mm[0] * t):int(x_mm[1] * t)] = color
        return tex
    return op


def _inner(res):
    return [c for c in res["candidates"] + res["stains"] + res["unjudged"] if c.get("inner")]


def test_table_colour_reaching_into_the_border_is_not_inner_whitening():
    """桌面的顏色混進邊框（定位的輪廓比真的切邊外面一點，d880 背面右下、左下 6.7、3.5 那種）：比邊框白，可是在「邊框→桌面」那條線上。"""
    res = damage.detect(*make(bg=TAN(), ops=(_paint(0.5 * TABLE + 0.5 * BLUE, (0.1, 0.35), (30.0, 32.0)),)))
    assert not _inner(res) and not [c["id"] for c in res["candidates"] if c["zone"] == "edge" and c["where"] == "top" and 29 < c["x_mm"] < 33]
    white = damage.detect(*make(bg=TAN(), ops=(_paint(0.3 * np.array((0.92, 0.92, 0.90)) + 0.7 * BLUE, (0.15, 0.3), (30.0, 31.0)),)))
    assert [c["id"] for c in _inner(white) if c["where"] == "top" and 29 < c["x_mm"] < 32]                      # 往白色偏的同樣大小：是磨白


def test_a_weak_inner_find_under_score_3_is_dropped():
    """內帶多找到、分數不到 3 的一小塊（c886 左邊 y 63.5 的 2.8 那種）不算；到 3 的照樣算。"""
    weak = damage.detect(*make(bg=TAN(), ops=(_paint(0.14 * np.array((0.92, 0.92, 0.90)) + 0.86 * BLUE, (0.15, 0.3), (30.0, 30.4)),)))
    assert not [c["id"] for c in weak["candidates"] + weak["stains"] + weak["unjudged"] if c["where"] == "top" and 29 < c["x_mm"] < 31]
    ok = damage.detect(*make(bg=TAN(), ops=(_paint(0.15 * np.array((0.92, 0.92, 0.90)) + 0.85 * BLUE, (0.15, 0.3), (30.0, 30.4)),)))
    hit = [c for c in _inner(ok) if c["where"] == "top" and 29 < c["x_mm"] < 31]
    assert hit and hit[0]["score"] >= damage.INNER_MIN_SCORE == 3.0


@pytest.fixture
def glare_on_TR(monkeypatch):
    """右上角固定一塊顆粒反光（最外圈的判法在那裡判不了；內帶在角上照樣判）。"""
    orig = damage._glare

    def forced(p):
        g, z = orig(p)
        g, s, m = g.copy(), p["ppm"], damage.MARGIN_MM
        g[int((m - 1) * s):int((m + 4) * s), int((m + 59) * s):int((m + 64) * s)] = True
        return g, z
    monkeypatch.setattr(damage, "_glare", forced)


def test_a_corner_in_glare_counts_as_judged_only_where_the_inner_band_found_whitening(glare_on_TR):
    clean = damage.detect(*make(bg=TAN()))["zones"]["corners"]
    assert clean["TR"]["judged_fraction"] < 0.5 and clean["TR"]["inner_judged_fraction"] > 0.5   # 內帶看過、什麼都沒找到：照舊是反光
    assert all(clean[k]["judged_fraction"] == 1.0 for k in ("TL", "BR", "BL"))
    res = damage.detect(*make(bg=TAN(), wear=("TR", 3.0), wear_mm=(0.15, 0.3)))
    hit = [c for c in res["candidates"] if c["where"] == "TR" and c.get("inner")]
    assert hit and not hit[0]["glare"] and res["zones"]["corners"]["TR"]["judged_fraction"] == 1.0


def test_a_hairline_on_a_corner_in_glare_is_not_wear_and_keeps_the_corner_in_glare(glare_on_TR):
    """40 px/mm、一個像素寬的亮線（切邊被照到）在反光的角上：內帶不算它，角照舊是反光（不能因為它說這個角看過）。"""
    hi, scene = 40.0, (4000, 3200)
    res = damage.detect(*make(bg=TAN(scene=scene), wear=("TR", 3.0), wear_mm=(0.1, 0.125), blur=0.5, ppm=hi, scene=scene))
    assert not [c["id"] for c in res["candidates"] + res["stains"] + res["unjudged"] if c["where"] == "TR"]
    assert res["zones"]["corners"]["TR"]["judged_fraction"] < 0.5 and res["zones"]["corners"]["TR"]["whitened_mm"] == 0


def test_the_inner_band_is_off_on_a_dark_background():
    res = damage.detect(*make(wear=("TL", 3.0), wear_mm=(0.15, 0.3)))
    assert not _inner(res)
    zones = list(res["zones"]["corners"].values()) + list(res["zones"]["edges"].values())
    assert all(z["inner_judged_fraction"] == 0 and z["inner_from_mm"] is None and z["need_de_inner"] is None for z in zones)
