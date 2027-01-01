"""第 20 輪：評分服務。算數的讀數互相矛盾要說（Q-053）；每一張照片的痕跡都列（Q-054）；斜線後面的總數另外說（R-021）。"""
import itertools
import random

import numpy as np
import pytest

pytest.importorskip("Vision")

import test_service as t
from tcg_grader import reference, service
from test_r19_service import back, told


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(reference, "ONLINE", False)


def two_way(lr, tb, ppm=13.0, **kw):
    return dict(back(lr, ppm, **kw), centring={"lr": [lr, round(100 - lr, 1)], "tb": [tb, round(100 - tb, 1)], "err_pp": 6.0, "method": "frame"})


# ---------------------------------------------------------------- 讀數矛盾（Q-053）

def test_two_trusted_backs_that_contradict_each_other_are_told(monkeypatch):
    """60/40 和 83/17，加減 6 碰不到：數字照舊是 83/17，另外列出 60/40 那張。順序反過來也一樣。"""
    for looks, k in (([back(60.0), back(83.0)], 0), ([back(83.0), back(60.0)], 1)):
        a = t.run_full(monkeypatch, looks)
        f = a["faces"]["back"]
        assert (a["ceiling"], a["score"]["value"], f["photo"], f["centring"]["lr"]) == (9, 34.0, 1 - k, [83.0, 17.0])
        assert f["centring_disagree"] == [{"photo": k, "lr": [60.0, 40.0], "tb": [50.0, 50.0], "px_per_mm": 13.0}] and a["faces"]["front"] is None


@pytest.mark.parametrize("a, b, apart", [
    ((60.0, 50.0), (72.0, 50.0), False), ((60.0, 50.0), (72.1, 50.0), True), ((50.0, 60.3), (50.0, 72.3), False), ((50.0, 60.3), (50.0, 72.4), True),
    ((44.0, 50.0), (56.0, 50.0), False), ((43.9, 50.0), (56.0, 50.0), True), ((40.0, 50.0), (60.0, 50.0), True),       # 偏的方向相反：寬邊一樣，還是矛盾
    ((60.0, 50.0), (60.0, 50.0), False),
    ((50.0, 4.1), (50.0, 16.1), False), ((50.0, 4.1), (50.0, 16.2), True),     # 剛好差 12：浮點數減出來是 12.000000000000002
])
def test_only_ranges_that_do_not_touch_count(monkeypatch, a, b, apart):
    for looks in ([two_way(*a), two_way(*b)], [two_way(*b), two_way(*a)]):
        assert len(t.run_full(monkeypatch, looks)["faces"]["back"]["centring_disagree"]) == apart


def test_a_reading_that_does_not_count_contradicts_nothing(monkeypatch):
    far = [back(95.0, 17.0, ok=False), dict(back(95.0), centring=None, can_judge=t.a_look("back", ok=False)["can_judge"]), t.a_look("front", centring={"lr": [90.0, 10.0], "tb": [50.0, 50.0], "err_pp": None, "method": "frame"}, ok=False)]
    for p in itertools.permutations([back(60.0)] + far):
        assert t.run_full(monkeypatch, list(p))["faces"]["back"]["centring_disagree"] == []
    f = t.run_full(monkeypatch, [back(60.0, ok=False), back(95.0, ok=False)])["faces"]["back"]        # 沒有一張算數
    assert f["centring_disagree"] == [] and f["centring"]["lr"] == [95.0, 5.0]
    for looks in ([t.with_label(), back(60.0), back(83.0)], [back(83.0), back(60.0), t.with_label()]):    # 看到標籤的字：什麼都不判
        f = t.run_full(monkeypatch, looks)["faces"]["back"]
        assert f["centring_disagree"] == [] and f["centring"] is None


def test_every_other_photo_is_compared_with_the_one_that_speaks(monkeypatch):
    a = t.run_full(monkeypatch, [back(83.0, 12.0), back(60.0, 13.5), back(62.0, 13.0), back(40.0, 11.0)])["faces"]["back"]
    assert a["photo"] == 1 and [(c["photo"], c["lr"][0], c["px_per_mm"]) for c in a["centring_disagree"]] == [(0, 83.0, 12.0), (3, 40.0, 11.0)]
    a = t.run_full(monkeypatch, [back(83.0, 11.0), back(60.0, 13.5), back(40.0, 12.0)])["faces"]["back"]
    assert [c["photo"] for c in a["centring_disagree"]] == [0, 2]              # 照照片的順序，不是照清楚的順序


# ---------------------------------------------------------------- 每一張照片的痕跡（Q-054）

def test_a_mark_only_the_second_best_photo_shows_is_kept(monkeypatch):
    for looks, best in (([back(60.0, 14.0, marks=[(1, 10)]), back(60.0, 13.0, marks=[(1.0, 10.8), (62, 40)])], 0), ([back(60.0, 13.0, marks=[(1.0, 10.8), (62, 40)]), back(60.0, 14.0, marks=[(1, 10)])], 1)):
        a = t.run_full(monkeypatch, looks)
        assert [(m["x_mm"], m["y_mm"], m["photo"], m["seen_in"], m["sure"]) for m in a["faces"]["back"]["marks"]] == [(1, 10, best, 2, "unsure"), (62, 40, 1 - best, 1, "unsure")]
        bare = t.run_full(monkeypatch, [dict(r, marks=[]) for r in looks])
        assert bare["faces"]["back"]["marks"] == [] and all(a[k] == bare[k] for k in ("ceiling", "ceiling_reasons", "score"))
    a = t.run_full(monkeypatch, [back(60.0, 14.0), back(60.0, 13.0, marks=[(1, 10)]), t.a_look("front", marks=[(62, 40)])])["faces"]
    assert [(m["photo"], m["y_mm"]) for m in a["back"]["marks"]] == [(1, 10)] and [(m["photo"], m["face"]) for m in a["front"]["marks"]] == [(2, "front")]    # 兩面不混


def test_two_marks_close_together_in_one_photo_are_both_listed(monkeypatch):
    """同一張照片裡差不到 1 mm 的兩個都列（和只有這一張時一樣）；別張照片在那裡看到的才併進來。"""
    pair = [(1.0, 10.0), (1.0, 10.8)]
    alone = t.run_full(monkeypatch, [back(60.0, 14.0, marks=pair)])["faces"]["back"]["marks"]
    assert [(m["x_mm"], m["y_mm"]) for m in alone] == pair
    for looks, best in (([back(60.0, 14.0, marks=pair), back(60.0, 13.0, marks=[(1.0, 10.4), (62, 40)])], 0), ([back(60.0, 13.0, marks=[(1.0, 10.4), (62, 40)]), back(60.0, 14.0, marks=pair)], 1)):
        got = t.run_full(monkeypatch, looks)["faces"]["back"]["marks"]
        assert [(m["x_mm"], m["y_mm"], m["photo"], m["seen_in"]) for m in got] == [(1.0, 10.0, best, 2), (1.0, 10.8, best, 2), (62, 40, 1 - best, 1)]


def test_label_text_still_stops_the_marks_of_every_photo(monkeypatch):
    for looks in itertools.permutations([t.with_label(), back(60.0, 14.0, marks=[(1, 10)]), back(60.0, 13.0, marks=[(62, 40)])]):
        assert t.run_full(monkeypatch, list(looks))["faces"]["back"]["marks"] == []


def test_the_union_does_not_depend_on_the_order(monkeypatch):
    """畫出來的 2–5 張照片，全部的排列（最多 120 種）：答案一樣；每個痕跡離列出來的某一個不到 1 mm，列出來的、不同照片的兩兩超過 1 mm。"""
    rng = random.Random(20)
    more = 0
    for n in range(40):
        looks = [two_way(rng.choice((50.0, 60.0, 72.0, 83.0)), rng.choice((50.0, 66.0)), rng.choice((11.5, 13.0, 13.0, 17.0)), ok=rng.random() < 0.7, number=str(i),    # number：兩張讀數不會一字不差
                         marks=[(rng.choice((0.2, 0.9, 1.7, 62.0)), rng.choice((10.0, 10.6, 40.0))) for _ in range(rng.randrange(4))]) for i in range(rng.randrange(2, 6))]
        first = told(t.run_full(monkeypatch, looks), range(len(looks)))
        for order in itertools.permutations(range(len(looks))):
            assert told(t.run_full(monkeypatch, [looks[i] for i in order]), order) == first
        kept, near = first["faces"]["back"]["marks"], lambda a, b: np.hypot(a["x_mm"] - b["x_mm"], a["y_mm"] - b["y_mm"]) <= service.SEEN_MM
        assert all(any(near(m, o) for o in kept) for r in looks for m in r["marks"]) and not any(near(a, b) for a, b in itertools.combinations(kept, 2) if a["photo"] != b["photo"])
        for m in kept:
            assert {k: v for k, v in m.items() if k not in ("photo", "seen_in")} in looks[m["photo"]]["marks"]
            assert m["seen_in"] == sum(any(near(m, o) for o in r["marks"]) for r in looks)
        more += any(m["photo"] != first["faces"]["back"]["photo"] for m in kept)
    assert more > 10


# ---------------------------------------------------------------- 總數（R-021）

@pytest.mark.parametrize("read, sent, want", [
    ("050/195", "050/195", "agrees"), ("50/195", "050 / 195 ", "agrees"), ("3/34", "003/034", "agrees"), ("051/195", "050/195", "agrees"),        # 只比總數
    ("050/195", "050/189", "differs"), ("149/14", "149/147", "differs"), ("003/130", "003/034", "differs"),
    ("050/195", "050", "not_read"), ("050/195", 50, "not_read"), ("050/195", None, "not_read"), ("050/195", "", "not_read"), ("050/195", "050/", "not_read"), ("050/195", "050/SV-P", "not_read"),
    ("MEP 110", "110/195", "not_read"), ("OP13-012", "OP13-012", "not_read"), (None, "050/195", "not_read"), ("050/195", "050/１９５", "not_read"), ("1234/567", "1234/567", "not_read"),    # 連續 7 個數字：編號不給，總數也不說
])
def test_the_total_has_three_answers(monkeypatch, read, sent, want):
    a = t.run_full(monkeypatch, [t.a_look("front", number=read)], {"number": sent})
    assert a["identity"]["total"] == want
    assert t.run_full(monkeypatch, [t.a_look("front", number=read)])["identity"]["total"] == "not_read"
    assert t.run_full(monkeypatch, [t.a_look("back")], {"number": sent})["identity"]["total"] == "not_read"


def test_quick_never_reads_the_total(monkeypatch):
    t.look(monkeypatch)
    assert service.quick(b"", {"number": "150/128"})["identity"] == {"name": None, "number": None, "matches_card": None, "total": "not_read"}


def asked(n=200):
    """畫出來的（正面讀到的, 送來的 card）。"""
    rng = random.Random(21)
    num = lambda: rng.choice(("", "0", "00")) + str(rng.choice((3, 34, 50))) + rng.choice(("", "/34", "/034", "/195", " / 128", "/SV-P"))
    for _ in range(n):
        yield ({"name": "Pikachu", "number": rng.choice((num(), num(), num(), num(), "MEP 110", "MEP 110/34", "XY04", "OP13-012", None))},
               rng.choice((None, {}, {"number": None}) + tuple({"number": v, "set": rng.choice((None, "MEP", "SVP"))} for v in (num(), num(), num(), num(), "MEP 110", "110", "xy4", "OP13-012", 50, ""))))


# 1341655 的 service._identity 對 asked() 每一個輸入的 matches_card（T 是、F 不是、- 沒得比），用那一版的程式算的
BEFORE = ("-FF--FFF---F---FFFFFFFT-FF--F-FTT-F-F-FF---FFF--F-FFFFFF-FT--FF-FFF-FFFFFF---F-T-F-F-FT-F---T---FFFF"
          "F-F-FF-FF--FT-FTT-T--F-FF-TF--F----F--F-FF--F-T-F-TFFF-FFT-FF-FT--FF-FFF-F--F-F--FFFFF-FFFFF--FT-T-T")


def test_matches_card_does_not_move():
    got = [service._identity(*q) for q in asked()]
    assert "".join({True: "T", False: "F", None: "-"}[a["matches_card"]] for a in got) == BEFORE and len(got) == 200
    assert {(a["matches_card"], a["total"]) for a in got} == {(m, x) for m in (True, False) for x in ("agrees", "differs", "not_read")} | {(None, "not_read")}
