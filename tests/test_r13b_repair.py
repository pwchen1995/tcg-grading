"""第 13b 輪的修理：複查找到的問題，每一條一個（修以前都不過）。全部用手做的結果，不跑管線、不讀 out/ 或 refs/、不連網。"""
import json
from pathlib import Path

import numpy as np
import pytest

import test_blacklabel as T
import test_cards as C
import test_r12_labels as R
import test_r13b_measure as MB
import test_r13b_qa as B
import test_web as W
from tcg_grader import cards, grade, reference, scan, sweep
from test_qa_verdict import cand, face, result

root = C.root                                                   # 收藏的資料夾換成暫存的（test_cards 的 fixture）


def _merge(*rs):
    return B._merge(rs)


def _merged(rs):
    return grade.card_merge([(r["id"], r) for r in rs])


# ---------------------------------------------------------------- Q-031：照片的白加掃光的形狀

def _swept(r):
    r["faces"]["front"]["candidates"][0].update(source="sweep", sources=["sweep"])
    return r


@pytest.mark.parametrize("swap", [False, True])
def test_one_look_of_relief_and_one_of_white_is_said_as_it_is(swap):
    """掃光一次、照片的白一次：不能升，也不能說「都看到白色」，也不能標成「可能是印刷」。"""
    rs = [_swept(B._white(1, kind="crease")), B._white(2)]
    s = B._site(_merge(*(rs[::-1] if swap else rs)))
    assert (s["status"], s["undecided"]) == ("suspect", None)
    assert s["text"] == "1 次掃描的掃光在這裡看到凸起或凹下，1 次的照片只看到白色；這張卡的圖印到邊、又沒有官方圖可以比對，白色可能是印刷，不能算又看到一次：先列為疑似"


def test_white_lines_the_sweep_also_saw_are_not_print():
    rs = [B._white(i, kind="scratch-like line", contrast=9.0) for i in (1, 2)]
    for r in rs:
        r["faces"]["front"]["candidates"][0].update(sources=["photo", "sweep"])
    assert B._site(_merge(*rs))["status"] == "decisive"
    assert B._site(_merge(B._white(1), *(_swept(B._white(i, kind="crease")) for i in (2, 3))))["status"] == "decisive"      # 掃光自己就有兩次


# ---------------------------------------------------------------- Q-033：壓痕當成沒檢查的那一面，影子不會因為重複就升

def _partial(k, short=False):
    f = MB.foil(0.4, 0.2) if short else MB.foil()
    f["candidates"] = [cand("d%d" % k, 1.0, 40.0, 6.3, where="left", zone="border", kind="crease", source="sweep")]
    return result("20990101-00000%d-aa0%d" % (k, k), {"front": f, "back": face()})


@pytest.mark.parametrize("short", [False, True])
def test_relief_on_a_face_that_does_not_count_as_checked_never_confirms_by_repeating(short):
    rs = [_partial(k, short) for k in (1, 2, 3)]
    m = _merged(rs[:2])
    s = B._site(m)
    assert (s["status"], m["counts"]["decisive"]) == ("suspect", 0) and m["predicted"].get("cap") in (None, 10)
    assert s["text"].startswith("2 次掃描的掃光都在同一個位置看到，但這一面的壓痕當成沒有檢查")
    assert B._site(_merged(rs))["status"] == "suspect"
    ok = [dict(r, faces=dict(r["faces"], front=dict(r["faces"]["front"], sweep=face()["sweep"]))) for r in rs[:2]]        # 掃滿的面：照舊升
    assert B._site(_merged(ok))["status"] == "decisive"


def test_your_yes_still_counts_on_such_a_face():
    rs = [_partial(1), _partial(2)]
    R._labelled(rs[0], "front", "d1", "damage")
    assert B._site(_merged(rs))["status"] == "decisive"


# ---------------------------------------------------------------- Q-032：沒檢查的面不可以有一個好像都檢查過的範圍

def _nick_low():
    """置中讓分數變成一個上面是 10 的範圍、正面大部分是閃膜。"""
    f = MB.foil(0.88, 0.12, 0.3)
    f["centering"] = dict(f["centering"], **{"worst": 55.6, "lr": 55.6, "left_pct": 55.6, "right_pct": 44.4, "worst_sigma": 0.6, "lr_sigma": 0.6})
    return result("20990101-000001-aa01", {"front": f, "back": face()})


def test_a_range_up_to_ten_is_at_most_ten_when_a_face_was_not_checked_for_dents():
    r = _nick_low()
    p = r["verdict"]["predicted"]
    assert p["low"] < p["high"] == 10, p                                                                                  # 真的是一個範圍
    assert p["text"] == "最多 10" and p["grade"] is None
    assert _merged([r])["predicted"]["text"] == "最多 10"
    r["faces"]["front"]["sweep"] = face()["sweep"]
    assert grade.verdict(r)["predicted"]["text"] == "%d–10" % p["low"]
    r["faces"]["front"]["sweep"] = None                                                                                   # 第 14 輪 L-1：沒有影片也一樣沒檢查，不再是例外（以前照第 10 輪 R1-5 寫範圍）
    assert grade.verdict(r)["predicted"]["text"] == "最多 10"
    r["faces"]["front"]["sweep"] = MB.foil(0.5, 0.0)["sweep"]                                                             # 掃到一半的影片：和閃膜一樣
    assert grade.verdict(r)["predicted"]["text"] == "最多 10"


def test_the_foil_sentence_names_the_number_that_decided():
    a, b = (grade.dent_text(["front"], {"front": MB.foil(s, 0.1015 + 0.8985 - s, 0.27)}) for s in (0.8985, 0.75))
    assert "只有約 89%（要 90%）" in a and "只有約 75%（要 90%）" in b and "判得了的約 27%" in a and "印刷圖案" in a


def test_corners_you_can_judge_are_not_pushed_out_by_the_foil():
    """最多 4 個原因：3 處確定的傷、背面兩個角沒看清楚、正面的閃膜。閃膜重掃也一樣，不可以把你可以做的那一件擠掉。"""
    hurt = [cand("d1", 62.0, 1.0, 20.0), cand("d2", 62.5, 40.0, 20.0, where="right", zone="edge", kind="edge nick"),
            cand("d3", 30.0, 40.0, 20.0, where="surface", zone="surface", kind="scratch-like line", contrast=-9.0)]
    back = face()
    for c in ("BL", "BR"):
        back["zones"]["corners"][c]["judged_fraction"] = 0.0
    r = result("20990101-000001-aa01", {"front": dict(MB.foil(), candidates=grade.merge([hurt])), "back": back})
    v = r["verdict"]
    assert len(v["reasons"]) == 4 and [x["corners"] for x in v["reasons"] if x.get("corners")] == [["BR", "BL"]], [x["text"] for x in v["reasons"]]
    assert any("閃膜" in n["text"] for n in v["note_items"])                                                               # 註記照樣講
    r["faces"]["front"]["sweep"] = None                                                                                  # 沒有影片（你可以補拍）：照舊一定留著
    assert any("沒有掃光影片" in x["text"] for x in grade.verdict(r)["reasons"])


# ---------------------------------------------------------------- Q-035：你的答案

@pytest.mark.parametrize("other", ["not", "faint"])
def test_your_no_on_another_scan_is_kept_next_to_your_yes(other):
    a, b = B._yes(1), R._labelled(B._shade(2), "front", "w2", other)
    s = B._site(_merge(a, b))
    c = B._site(_merge(a, B.Q._clean_scan("weak", 2)))
    assert s["answered_in"] == [b["id"]] and c["answered_in"] == []


@pytest.mark.parametrize("swap", [False, True])
def test_two_yeses_of_different_kinds_use_the_lower_cap_whatever_the_scores(swap):
    a, b = B._shade(1, "crease"), B._shade(2, "pressure mark / dent")
    b["faces"]["front"]["candidates"][0]["score"] = 9.0                                                                   # 上限高的那一種分數比較高
    a, b = R._labelled(a, "front", "w1", "damage"), R._labelled(b, "front", "w2", "damage")
    s = B._site(_merge(*((b, a) if swap else (a, b))))
    assert (s["status"], s["kind"]) == ("decisive", "crease")
    assert _merge(a, b)["predicted"]["text"] == a["verdict"]["predicted"]["text"]


# ---------------------------------------------------------------- Q-036：讀到的卡

def test_the_kind_found_by_the_official_picture_is_stored(monkeypatch):
    """卡面看不出是哪一種卡、照片對上英文的官方圖：存下來的 identify.game 也要是 pokemon-en，不然整張卡照樣說看不出。"""
    idn = {"face": "front", "name": "Somebody", "number": "150/217", "set_hint": None, "confidence": 1.0, "game": None, "mark": None, "upside_down": False, "back_design": None}

    def official(*a, **kw):
        idn["game"] = "pokemon-en"
        return {"status": "same"}
    loc = {"px_per_mm": 30.0, "bow_mm": {}, "Hinv": [], "edge_curve": {}}
    img = np.zeros((8, 8, 3), np.float32)
    for name, f in dict(_open=lambda p: (img, None), _locate_upright=lambda rgb, ex: (rgb, loc, idn, False), _app_shot=lambda *a: None, _slab_info=lambda *a: None,
                        _outline=lambda l: None, ultra_wide=lambda p: False, file_info=lambda p: {}, _render_views=lambda *a: [], _known_entries=lambda *a: []).items():
        monkeypatch.setattr(scan, name, f)
    monkeypatch.setattr(scan.quality, "check", lambda *a: {"pass": False, "fail": ["x"]})
    monkeypatch.setattr(reference, "official", official)
    out = scan.analyse_face(Path("front.jpg"), "front", None, None, None, lambda t: None, "20990101-000001-aa01")
    assert out["identify"]["game"] == "pokemon-en"


def test_a_name_without_a_number_does_not_win_over_the_same_card_read_whole(root):
    """同名次數一樣時用也讀到編號的；同一個名字最近一次沒讀到編號，用前一次讀到的。"""
    whole, bare = dict(B.OP_CARD), dict(B.OP_CARD, number=None)
    c = B._card_of(root, whole, bare)
    assert (c["name"], c["sub"]) == ("Somebody", "OP99-123")
    other = dict(B.OP_CARD, name="Someone", number=None)
    c = B._card_of(root, whole, other)
    assert (c["name"], c["sub"]) == ("Somebody", "OP99-123")


def test_renaming_the_card_keeps_the_question_and_the_number_still_follows_the_scans(root):
    c = B._card_of(root, B.MISREAD, B.OP_CARD)
    cards.update_card("c001", {"name": "我的卡"})
    c = cards.card_page("c001")
    assert c["name"] == "我的卡" and c["card_read"]["conflict"]["answered"] is False and c["sub"] == "OP99-123"
    cards.update_card("c001", {"sub": "自己填"})
    cards.overview()
    assert cards.card_page("c001")["sub"] == "自己填"


@pytest.mark.parametrize("swap", [False, True])
def test_choosing_one_read_answers_the_question_and_moves_kind_and_number(root, swap):
    c = B._card_of(root, *((B.MISREAD, B.OP_CARD) if swap else (B.OP_CARD, B.MISREAD)))
    cf = c["card_read"]["conflict"]
    assert cf["answered"] is False and [x["text"] for x in cf["choices"]] == ["海賊王卡 OP99-123", "看不出是哪一種卡 123/280"]
    cards.update_card("c001", {"read": cf["choices"][1]["scan"]})
    c = cards.card_page("c001")
    assert (c["sub"], c["name"], c["card_read"]["game"], c["card_read"]["conflict"]["answered"]) == ("123/280", "Sornebody", None, True)
    cards.overview()
    assert cards.card_page("c001")["sub"] == "123/280"                                                                    # 重新整理不會跳回去
    new = B._read(root, C.T["c"], dict(B.OP_CARD, number="OP99-124"))                                                     # 又掃到第三種讀法：再問一次
    cards.overview()
    if new not in cards.card_page("c001")["scans"]:
        cards.assign(new, {"card": "c001"})
    assert cards.card_page("c001")["card_read"]["conflict"]["answered"] is False


def test_a_read_that_is_not_on_the_card_is_refused(root):
    B._card_of(root, B.OP_CARD, B.MISREAD)
    with pytest.raises(ValueError):
        cards.update_card("c001", {"read": C.T["c"]})


def test_a_card_whose_name_was_not_read_keeps_the_confidence_of_its_number():
    """以前是 0.0：編號讀得清清楚楚的海賊王，會輸給任何一次讀錯的。"""
    line = {"text": "OP99-123 SR", "box_mm": [40, 82, 12, 2], "confidence": 0.9, "reads": 1}
    name = {"text": "Somebody", "box_mm": [20, 74, 25, 4], "confidence": 0.5, "reads": 1}
    assert reference._parse_onepiece([line])[:4] == (None, "OP99-123", "OP99", 0.9)
    assert reference._parse_onepiece([line, name])[3] == 0.5


@W.needs_node
def test_page_the_buttons_send_the_scan_that_was_read(root):
    c = B._card_of(root, B.OP_CARD, B.MISREAD)
    slim = {k: c.get(k) for k in ("id", "name", "name_by", "card_read")}
    done = json.loads(json.dumps(slim))
    done["card_read"]["conflict"]["answered"] = True
    bare = json.loads(json.dumps(slim))
    del bare["card_read"]["conflict"]["choices"], bare["card_read"]["conflict"]["answered"]                              # 舊的伺服器
    body = """const flat = txt;
      const btns = (n) => n.kids.flat().filter((k) => k && k.tag === 'button'), out = [];
      const a = readPick(%s, () => out.push('again')), b = readPick(%s, () => 0), o = readPick(%s, () => 0);
      await btns(a)[1].attrs.onclick();
      return [flat(a), btns(a).map((x) => !!x.attrs.disabled), sent, out, flat(b), btns(b).map((x) => !!x.attrs.disabled), btns(o).length, flat(o), readPick({card_read: null}, 0), flat(conflictLine(%s))];""" % (
        B._dump(slim), B._dump(done), B._dump(bare), B._dump(done))
    a, off, sent, again, b, boff, n_old, old, none, line = W.run_async(["readPick", "conflictLine"], body,
        "const sent = [], cardPost = async (c, b) => (sent.push(b), c), numText = (t) => t;")
    cf = slim["card_read"]["conflict"]
    assert cf["text"] in a and off == [False, False] and sent == [{"read": cf["choices"][1]["scan"]}] and again == ["again"]
    assert "核對過了" in b and boff == [True, False] and n_old == 0 and cf["text"] in old and none is None and line == ""
    assert not any(w in a + b + old for w in B.BAD + B.FORBIDDEN) and "readPick(c" in W.JS.split("'整理'")[1][:200]
