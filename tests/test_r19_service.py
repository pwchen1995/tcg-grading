"""第 19 輪：評分服務。算數的背面只有一個誤差（Q-047）；照片的順序不影響答案（Q-048）。"""
import itertools
import json
import random

import pytest

pytest.importorskip("Vision")

import test_service as t
from tcg_grader import reference, service

WIDES = [w / 10 for w in range(500, 1001)]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(reference, "ONLINE", False)


# ---------------------------------------------------------------- 一個誤差（Q-047）

def test_ceiling_and_the_score_range_say_the_same(monkeypatch):
    """寬邊 50.0–100.0 每 0.1：ceiling 10 ⇔ high ≥ 50（75/25）⇔ 寬邊 ≤ 81.0；ceiling ≥ 9 ⇔ high ≥ 20（90/10）⇔ 寬邊 ≤ 96.0。"""
    for w in WIDES:
        r = t.judged("back", 50.0, w)
        top, high = service._ceiling([r])[0], service._score([r])["high"]
        assert (top == 10) == (high >= 50) == (w <= 81.0), w
        assert (top >= 9) == (high >= 20) == (w <= 96.0), w
    for w in (50.0, 78.0, 81.0, 81.1, 96.0, 96.1):         # 從整個答案看也一樣，而且兩個 err_pp 是同一個數字
        a = t.look(monkeypatch, face="back", off=1.0, left=w)[4]
        assert (a["ceiling"] == 10) == (a["score"]["high"] >= 50) == (w <= 81.0) and (a["ceiling"] >= 9) == (a["score"]["high"] >= 20) == (w <= 96.0)
        assert a["centring"]["err_pp"] == a["score"]["parts"]["back_centring"]["err_pp"] == 6.0


# ---------------------------------------------------------------- 照片的順序（Q-048）

def back(lr, ppm=13.0, **kw):
    return t.a_look("back", ppm, centring={"lr": [lr, round(100 - lr, 1)], "tb": [50.0, 50.0], "err_pp": 6.0, "method": "frame"}, **kw)


def told(a, order, twin=lambda i: i):
    """答案裡的照片編號換回原來那一張；其他一個字都不動。twin：讀數一字不差的幾張，痕跡和不合的讀數記在哪一張都一樣（第 20 輪加的兩個欄位）。"""
    a = json.loads(json.dumps(a))
    for f in a["faces"].values():
        if f:
            f["photo"], f["also"] = order[f["photo"]], sorted(order[i] for i in f["also"])
            for m in f["marks"]:
                m["photo"] = twin(order[m["photo"]])
            f["centring_disagree"].sort(key=lambda c: order[c["photo"]])
            for c in f["centring_disagree"]:
                c["photo"] = order[c["photo"]]
    a["skipped"] = sorted(({**s, "photo": order[s["photo"]]} for s in a["skipped"]), key=lambda s: s["photo"])
    return a


def test_two_backs_as_sharp_as_each_other_the_worse_reading_speaks(monkeypatch):
    for looks in ([back(60.0), back(70.0)], [back(70.0), back(60.0)], [back(60.0), back(30.0)], [back(30.0), back(60.0)]):
        a = t.run_full(monkeypatch, looks)
        assert max(a["faces"]["back"]["centring"]["lr"]) == 70.0 and a["score"]["value"] == 60.0 and a["score"]["parts"]["back_centring"]["wide"] == 70.0
    for looks in ([back(60.0), back(83.0)], [back(83.0), back(60.0)]):     # 上限、理由、分數、讀數都來自同一張
        a = t.run_full(monkeypatch, looks)
        assert a["ceiling"] == 9 and a["ceiling_reasons"] == [{"face": "back", "kind": "centring", "where": "lr", "cap": 9}]
        assert a["score"]["value"] == 34.0 and a["faces"]["back"]["centring"]["lr"] == [83.0, 17.0]


def test_trusted_then_sharper_then_worse(monkeypatch):
    for looks, want in (([back(90.0, 20.0, ok=False), back(70.0, 12.0), back(60.0, 13.0)], 60.0), ([back(80.0, 13.0, ok=False), back(60.0, 13.0)], 60.0),
                        ([back(80.0, 12.9), back(60.0, 13.0), back(65.0, 13.0)], 65.0)):
        for p in itertools.permutations(looks):
            assert t.run_full(monkeypatch, list(p))["faces"]["back"]["centring"]["lr"][0] == want


def drawn(rng):
    """一張畫出來的讀數：值故意選得很少，常常一樣。"""
    face, ok, ppm = rng.choice(("front", "back")), rng.random() < 0.6, rng.choice((12.0, 13.0, 13.0, 17.5))
    lr, tb = rng.choice((30.0, 40.0, 50.0, 60.0, 70.0, 83.0)), rng.choice((50.0, 40.0, 60.0, 97.0))
    cen = {"lr": [lr, 100 - lr], "tb": [tb, 100 - tb], "err_pp": service.ERR_PP[face] if ok else None, "method": "frame"}
    if not ok and rng.random() < 0.4:
        cen = None
    return t.a_look(face, ppm, ok=ok, centring=cen, centring_why=None if cen else "outline_unsure", sharp=rng.random() < 0.5, number=rng.choice(("150/128", "151/128", None)),
                    name=rng.choice(("Pikachu", "Raichu")), marks=[(rng.choice((1, 1.5, 40)), rng.choice((10, 10.5))) for _ in range(rng.randrange(3))])


def test_no_field_depends_on_the_order(monkeypatch):
    rng, extra = random.Random(19), (None, t.lost("no_card"), t.lost("cut_off", 2), t.with_label(), t.with_label(company="PSA", grade="10", grade_num=10), t.with_label(company="other", grade="9", grade_num=9))
    ties = 0
    for n in range(300):
        looks = [drawn(rng) for _ in range(rng.randrange(2, 7))]
        if n % 4 == 0:
            looks[-1] = dict(looks[0])                      # 兩張讀數一字不差
        if n % 5 == 0:
            looks[rng.randrange(len(looks))] = rng.choice(extra)
        same = lambda i: json.dumps(looks[i], sort_keys=True)
        twin = lambda i: next(j for j in range(len(looks)) if same(j) == same(i))
        first = told(t.run_full(monkeypatch, looks, {"number": "150"}), range(len(looks)), twin)
        for _ in range(6):
            order = rng.sample(range(len(looks)), len(looks))
            a = told(t.run_full(monkeypatch, [looks[i] for i in order], {"number": "150"}), order, twin)
            for f, g in ((a["faces"][k], first["faces"][k]) for k in ("front", "back")):
                if f and g and f["photo"] != g["photo"]:    # 讀數一字不差的兩張：說哪一張都一樣
                    assert same(f["photo"]) == same(g["photo"])
                    f.update(photo=g["photo"], also=g["also"])
                    ties += 1
            assert a == first
    assert ties                                             # 真的抽到過一模一樣的
