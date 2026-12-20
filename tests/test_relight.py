"""會動的卡片（tcg_grader/relight.py）的測試。執行：python -m pytest -q tests/test_relight.py

全部用測試裡合成的卡片和影片：一條橫的亮帶從上往下掃過卡面，影片裡的格故意打亂順序；
上邊框有一個只有在亮帶靠近 y = 12 mm 時才看得到的痕跡（已知最明顯的是哪一格）。檔案都寫在 pytest 的暫存資料夾。
"""
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tcg_grader import relight, store, sweep

PPM16, M = sweep.PPM, sweep.MARGIN_MM
W16, H16 = sweep._size()
DENT = {"id": "sweep-back-border-x320-y015", "x_mm": 32.0, "y_mm": 1.5, "w_mm": 5.0, "h_mm": 0.4}
CLEAN = {"id": "border-left-x015-y500", "x_mm": 1.5, "y_mm": 50.0, "w_mm": 0.4, "h_mm": 0.4}
DENT_LIGHT_Y = 12.0         # 亮帶中心在這裡時痕跡最明顯


def _lin(u8):
    v = u8 / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.clip(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)


def make_card(rng):
    """16 px/mm 的轉正卡面：深藍邊框 3 mm + 有很多細節的圖案（特徵點、印刷特徵夠多）。"""
    art = np.zeros((H16, W16, 3), np.float32)
    for cell, amp in ((96, 0.30), (24, 0.2), (6, 0.12)):
        n = rng.random((H16 // cell + 2, W16 // cell + 2, 3)).astype(np.float32)
        art += amp * cv2.resize(n, (W16, H16), interpolation=cv2.INTER_CUBIC)
    art = (np.clip(0.1 + art, 0, 1) * 255).astype(np.uint8)
    for _ in range(40):
        c = (int(rng.uniform(0, W16)), int(rng.uniform(0, H16)))
        cv2.circle(art, c, int(rng.uniform(8, 60)), tuple(int(v) for v in rng.uniform(25, 230, 3)), int(rng.integers(1, 4)))
    x = np.arange(W16)[None, :] / PPM16 - M
    y = np.arange(H16)[:, None] / PPM16 - M
    img = np.empty((H16, W16, 3), np.uint8)
    img[:] = (30, 45, 110)
    inner = (x > 3) & (x < 60) & (y > 3) & (y < 85)
    img[inner] = art[inner]
    return cv2.GaussianBlur(img, (0, 0), 0.8), x, y


def lit(card, x, y, ly, rng):
    """亮帶中心在 y = ly mm（σ 6 mm）的一格。痕跡：x 29.5–34.5、y 1.3–1.7 的細線，亮帶中心離 DENT_LIGHT_Y 越近越亮。"""
    band = 0.55 * np.exp(-((y - ly) ** 2) / (2 * 6.0 ** 2)) * np.ones_like(x)
    dent = ((np.abs(x - 32.0) < 2.5) & (np.abs(y - 1.5) < 0.2)).astype(np.float32)
    dent = cv2.GaussianBlur(dent, (0, 0), 1.0) * 0.35 * np.exp(-((ly - DENT_LIGHT_Y) ** 2) / (2 * 2.5 ** 2))
    out = _lin(card) * 0.9 + (band + dent)[..., None]
    return _srgb(cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.6) + rng.normal(0, 0.002, out.shape).astype(np.float32))


def to_camera(rect, Hm, size, bg, dxy=(0.0, 0.0)):
    """轉正圖 → 相機畫面（卡片外是背景）。"""
    T = np.array([[1, 0, dxy[0]], [0, 1, dxy[1]], [0, 0, 1.0]]) @ Hm
    w, h = size
    cam = cv2.warpPerspective(rect, T, (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpPerspective(sweep._nominal_mask().astype(np.uint8), T, (w, h), flags=cv2.INTER_NEAREST) > 0
    return np.where(inside[..., None], cam, bg)


def camera(rng, ppm=11.0, size=(840, 1100)):
    """卡片四角在畫面上的位置（有一點透視）和 轉正 px → 畫面 px 的矩陣。"""
    w, h = size
    c = np.array([w / 2, h / 2])
    half = np.array([[-31.5, -44], [31.5, -44], [31.5, 44], [-31.5, 44]]) * ppm
    corners = half * (1 + 0.03 * np.array([[1], [-1], [0.5], [-0.5]])) + c
    m = M * PPM16
    src = np.float32([[m, m], [m + 63 * PPM16, m], [m + 63 * PPM16, m + 88 * PPM16], [m, m + 88 * PPM16]])
    return np.float32(corners), cv2.getPerspectiveTransform(src, np.float32(corners))


@pytest.fixture(scope="module")
def scene():
    """一段 30 格的影片（亮帶從 y −2 掃到 90 mm，格的時間順序打亂）、一張平光照片、四角。"""
    rng = np.random.default_rng(7)
    card, x, y = make_card(rng)
    size = (840, 1100)
    corners, Hm = camera(rng, size=size)
    bg = cv2.resize(rng.integers(60, 200, (size[1] // 50, size[0] // 50, 3)).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
    photo = to_camera(_srgb(_lin(card) * 0.9), Hm, size, bg)
    ly = np.linspace(-2.0, 90.0, 30)
    order = rng.permutation(30)                                    # 影片第 i 格 = 亮帶在 ly[order[i]]
    d = Path(tempfile.mkdtemp(prefix="test_relight_"))                 # 跑完整個刪掉，不留檔案
    video = d / "back_sweep.mov"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(30):
        f = to_camera(lit(card, x, y, ly[order[i]], rng), Hm, size, bg, rng.uniform(-3, 3, 2))
        wr.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    wr.release()
    yield {"dir": d, "video": video, "photo": photo, "corners": corners, "ly": ly[order], "card": card, "x": x, "y": y,
            "Hm": Hm, "size": size, "bg": bg}
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def built(scene):
    out = scene["dir"] / "pack"
    man = relight.build_face(scene["video"], scene["photo"], out, scene["corners"], None, [DENT, CLEAN], face="back")
    return out, man


def test_pack_is_ordered_by_light(scene, built):
    """影片的格是亂的；包裡要照亮帶的位置由上往下排，估計的光位置和真的差不到 3 mm。"""
    out, man = built
    assert man["usable"], man["why_unusable"]
    assert relight.N_MIN <= len(man["frames"]) <= relight.N_MAX
    assert man["axis"]["name"] == "+y"
    true_y = [scene["ly"][f["video_frame"]] for f in man["frames"]]
    assert all(b > a for a, b in zip(true_y, true_y[1:])), true_y
    along = [f["light_along_axis_mm"] for f in man["frames"]]
    assert all(b > a for a, b in zip(along, along[1:]))
    assert man["quality"]["light_monotonic"]
    for f, t in zip(man["frames"], true_y):
        if 8 < t < 80:                                             # 亮帶一半跑出卡外時中心會被卡邊截掉
            assert abs(f["light_mm"][1] - t) < 3.0, (f["light_mm"], t)
            assert f["light_band_seen"], f                          # 一條 σ 6 mm 的亮帶：看得到光帶
    assert all(f["card_outside_video"] in (None, 0.0) for f in man["frames"])   # 卡片一直在畫面裡
    assert sorted(p.name for p in out.glob("*.jpg")) == [f["file"] for f in man["frames"]]
    assert man["pack_bytes"] <= relight.MAX_PACK_BYTES
    assert json.loads((out / "manifest.json").read_text())["frames"] == man["frames"]


def test_registration_jitter_small(built):
    _, man = built
    assert man["quality"]["jitter_pairs_measured"] >= len(man["frames"]) // 2
    assert man["quality"]["jitter_max_pair_mm"] < relight.MAX_JITTER_MM


def test_jitter_measures_a_known_shift(built):
    """把一格平移 0.10 mm，量到的抖動要在 0.07–0.13 mm（量法本身不會把位移量成 0）。"""
    out, man = built
    a = cv2.cvtColor(cv2.imread(str(out / man["frames"][0]["file"])), cv2.COLOR_BGR2RGB)
    b = cv2.warpAffine(a, np.float32([[1, 0, 0.10 * relight.PPM], [0, 1, 0]]), a.shape[1::-1], flags=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
    inside = relight._outline_mask(None)
    no_glare = np.zeros((inside.shape[0] // 4 + 1, inside.shape[1] // 4 + 1))
    med, _, n = relight._jitter(a, b, no_glare, no_glare, inside)
    assert n >= 10 and 0.07 < med < 0.13, (med, n)


def test_peak_is_where_the_dent_shows(scene, built):
    """痕跡最明顯的那一格 = 亮帶最靠近 y 12 mm 的那幾格之一；乾淨的邊框 = null。"""
    _, man = built
    p = man["peaks"][DENT["id"]]
    assert p["frame"] is not None and p["z"] >= sweep.Z_GROW
    t = scene["ly"][man["frames"][p["frame"]]["video_frame"]]
    assert abs(t - DENT_LIGHT_Y) < 5.0, t
    assert man["peaks"][CLEAN["id"]]["frame"] is None and man["peaks"][CLEAN["id"]]["why_null"]


def test_brightness_as_recorded_and_outside_grey(scene, built):
    """沒有逐格調亮暗：每一格卡面的平均線性亮度 ÷ 原始那一格的，所有格都一樣（差 2% 以內）；亮帶在中間的格比在上面的亮很多。
    卡片外 0.4 mm（規定的上限，寫死在這裡，不讀 relight 的常數）以外是平的灰。"""
    out, man = built
    imgs = [cv2.imread(str(out / f["file"]), cv2.IMREAD_GRAYSCALE).astype(float) for f in man["frames"]]
    rng = np.random.default_rng(11)
    ys = slice(int((6 + M) * PPM16), int((82 + M) * PPM16))
    xs = slice(int((6 + M) * PPM16), int((57 + M) * PPM16))
    ys12 = slice(int((6 + M) * relight.PPM), int((82 + M) * relight.PPM))
    xs12 = slice(int((6 + M) * relight.PPM), int((57 + M) * relight.PPM))
    ratios = []
    for f in man["frames"]:
        src = lit(scene["card"], scene["x"], scene["y"], scene["ly"][f["video_frame"]], rng)
        got = cv2.cvtColor(cv2.imread(str(out / f["file"])), cv2.COLOR_BGR2RGB)
        ratios.append(_lin(got[ys12, xs12]).mean() / _lin(src[ys, xs]).mean())
    ratios = np.array(ratios)
    assert ratios.max() / ratios.min() < 1.02, ratios.round(3)
    true_y = [scene["ly"][f["video_frame"]] for f in man["frames"]]
    k_mid = int(np.argmin([abs(t - 44) for t in true_y]))
    k_top = int(np.argmin([abs(t - 5) for t in true_y]))
    row = slice(int((42 + M) * relight.PPM), int((46 + M) * relight.PPM))
    col = slice(int((10 + M) * relight.PPM), int((53 + M) * relight.PPM))
    assert imgs[k_mid][row, col].mean() - imgs[k_top][row, col].mean() > 40
    assert 1.0 <= man["gain"]["value"] <= 1.6
    far = ~(cv2.dilate(relight._outline_mask(None).astype(np.uint8), relight._disc(0.4 + 0.8)) > 0)   # 0.4 mm 是規定；+0.8 給 JPEG 8×8 方塊的漣漪
    for im in imgs:
        assert np.abs(im[far] - relight.GREY).max() <= 4


def test_card_outside_video_is_grey_and_never_a_peak(scene):
    """卡片下緣約 2 mm 跑出畫面：那裡塗灰、每一格都記下比例，下緣的候選不會拿補出來的像素當最明顯的格。"""
    rng = np.random.default_rng(5)
    s = scene
    frames = [to_camera(lit(s["card"], s["x"], s["y"], ly, rng), s["Hm"], s["size"], s["bg"], (0.0, 90.0)) for ly in np.linspace(-2, 90, 16)]
    bottom = {"id": "edge-bottom-x315-y874", "x_mm": 31.5, "y_mm": 87.4, "w_mm": 3.0, "h_mm": 0.4}
    out = s["dir"] / "outside"
    man = relight.build_face(frames, s["photo"], out, s["corners"], None, [bottom, DENT], face="back")
    assert man["usable"], man["why_unusable"]
    if man["quality"]["card_outside_video_max"] is None:
        pytest.skip("這一版 sweep._register 沒有給 outside")
    assert all(f["card_outside_video"] > 0.005 for f in man["frames"]), [f["card_outside_video"] for f in man["frames"]]
    rows = slice(int((87.3 + M) * relight.PPM), int((87.8 + M) * relight.PPM))
    cols = slice(int((10 + M) * relight.PPM), int((53 + M) * relight.PPM))
    for f in man["frames"]:
        im = cv2.imread(str(out / f["file"]), cv2.IMREAD_GRAYSCALE).astype(float)
        assert np.abs(im[rows, cols] - relight.GREY).max() <= 8, f["file"]
    p = man["peaks"][bottom["id"]]
    assert p["frame"] is None and "沒拍到" in p["why_null"], p
    assert man["peaks"][DENT["id"]]["frame"] is not None              # 上邊框照樣找得到


def test_light_barely_moves_is_unusable(scene):
    """亮帶只在 y 40–44 mm 動：整包標成不能用、寫原因，不出任何格。"""
    rng = np.random.default_rng(3)
    s = scene
    tmp_path = s["dir"] / "still"
    frames = [to_camera(lit(s["card"], s["x"], s["y"], ly, rng), s["Hm"], s["size"], s["bg"]) for ly in np.linspace(40, 44, 14)]
    man = relight.build_face(frames, s["photo"], tmp_path / "pack", s["corners"], None, [DENT], face="back")
    assert not man["usable"] and "光幾乎沒動" in man["why_unusable"]
    assert not list((tmp_path / "pack").glob("*.jpg"))
    assert json.loads((tmp_path / "pack" / "manifest.json").read_text())["usable"] is False


def test_never_writes_into_scans(scene, monkeypatch):
    """輸出資料夾在掃描紀錄裡面就拒絕；命令列跑一次假的掃描，寫到 --out。"""
    tmp_path = scene["dir"] / "cli"
    scans = tmp_path / "scans"
    sid = "20990101-000000-abcd"
    up = scans / sid / "upload"
    up.mkdir(parents=True)
    monkeypatch.setattr(store, "ROOT", scans)
    with pytest.raises(ValueError):
        relight.build_face(scene["video"], scene["photo"], scans / sid / "relight", scene["corners"])
    cv2.imwrite(str(up / "back.jpg"), cv2.cvtColor(scene["photo"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    (up / "back_sweep.mov").write_bytes(scene["video"].read_bytes())
    src = np.float32([[0, 0], [63, 0], [63, 88], [0, 88]])
    Hinv = cv2.getPerspectiveTransform(src, scene["corners"]).tolist()          # 卡片 mm → 照片 px，和 result.json 的 geom 一樣
    (scans / sid / "result.json").write_text(json.dumps({"faces": {"back": {"geom": {"Hinv": Hinv}, "candidates": [DENT]}}}))
    before = sorted(p.name for p in (scans / sid).rglob("*"))
    relight.main([sid, "--out", str(tmp_path / "out")])
    assert sorted(p.name for p in (scans / sid).rglob("*")) == before
    man = json.loads((tmp_path / "out" / sid / "back" / "manifest.json").read_text())
    assert man["usable"] and DENT["id"] in man["peaks"]
    assert not (tmp_path / "out" / sid / "front").exists()


def test_build_stops_when_asked_to_give_way(scene):
    """伺服器有掃描在等（should_stop 回 True）：馬上停，不寫 manifest，讓呼叫的人之後再做。"""
    out = scene["dir"] / "yield"
    with pytest.raises(relight.Interrupted):
        relight.build_face(scene["video"], scene["photo"], out, scene["corners"], None, [DENT], face="back", should_stop=lambda: True)
    assert not (out / "manifest.json").exists()


def test_pack_between_the_soft_and_hard_size_is_still_usable(scene, monkeypatch):
    """品質降到 64 還超過 2.5 MB、但在 3.5 MB 內（滿版閃卡正面 UMB1 3.2 MB、UMB2 3.0 MB）：照樣能用。"""
    real = cv2.imencode
    monkeypatch.setattr(relight, "N_MAX", 20)
    monkeypatch.setattr(relight, "N_MIN", 12)
    def fat(ext, img, params=None):                                    # 每一格補到 150 kB（JPEG 後面多的 0 讀圖時不管）
        ok, enc = real(ext, img, params or [])
        return ok, np.concatenate([enc.ravel(), np.zeros(max(0, 150_000 - enc.size), np.uint8)])
    monkeypatch.setattr(relight.cv2, "imencode", fat)
    man = relight.build_face(scene["video"], scene["photo"], scene["dir"] / "fat", scene["corners"], None, [DENT], face="back")
    assert relight.MAX_PACK_BYTES < man["pack_bytes"] <= relight.HARD_PACK_BYTES, man["pack_bytes"]
    assert man["usable"], man["why_unusable"]
