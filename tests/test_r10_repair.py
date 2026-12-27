"""第 10 輪修復：三位審查員的發現（R1-*、R2-*、R3-*），每一條修了的一個測試。全部是編的結果、編的卡片資料，不連網、不碰真的 out/scans。"""
import json

import pytest

import test_app as A
from test_cards import T, real, root  # noqa: F401（root 是 fixture）
from test_identity import db, offline  # noqa: F401（db 是 fixture，offline 自動套用：不連網）
from test_qa_labels import SPOT, _lab, _rerun, _was
from test_qa_verdict import _doubt_card, _relabel, cand, cen, face, result
from test_web import needs_node, run_js
from tcg_grader import cards, grade, reference, scan, store

PRED = ("text", "low", "high", "worst", "worst_text", "basis")


# ---------------------------------------------------------------- R2-1：「看不出來」蓋掉「不是」（或反過來），取消時還原

def test_r2_1_taking_back_faint_over_not_restores_not_and_the_other_way(monkeypatch, root):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    scan.label(sid, "back", "s-1", "not")
    scan.label(sid, "back", "s-1", "faint")
    assert _lab(sid) == {"s-1": "faint"} and _was(sid) == {"s-1": "not"}
    _rerun(monkeypatch, sid, move={"s-1": "s-1-moved"})                    # 重算、id 換了：記的跟著搬
    assert _lab(sid) == {"s-1-moved": "faint"} and _was(sid) == {"s-1-moved": "not"}
    scan.label(sid, "back", "s-1-moved", None)
    assert _lab(sid) == {"s-1-moved": "not"} and _was(sid) == {}
    scan.label(sid, "back", "s-1-moved", "faint")                         # 「不是」→「看不出來」→「不是」→ 取消：回到「看不出來」
    scan.label(sid, "back", "s-1-moved", "not")
    scan.label(sid, "back", "s-1-moved", None)
    assert _lab(sid) == {"s-1-moved": "faint"}


def test_r2_1_an_older_damage_answer_still_wins_over_the_switch(root):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    for v in ("damage", "not", "faint"):
        scan.label(sid, "back", "s-1", v)
    assert _was(sid) == {"s-1": "damage"}
    scan.label(sid, "back", "s-1", None)
    assert _lab(sid) == {"s-1": "damage"} and _was(sid) == {}


# ---------------------------------------------------------------- R2-6：「還在的算傷」收回時不刪你後來改按的答案

def test_r2_6_a_rerun_keeps_the_owners_not_over_an_automatic_damage(monkeypatch, root):
    sid = real(root, T["a"], cands={"back": [SPOT()]})
    scan.label(sid, "back", "s-1", "damage")
    store.update(sid, lambda r: r.update(compare={"with": None, "faces": {}, "confirmed": {"back": ["s-1"]}}))   # 自動標的「是傷」
    scan.label(sid, "back", "s-1", "not")                                 # 你後來改按「不是」
    assert _was(sid) == {"s-1": "damage"}
    _rerun(monkeypatch, sid)
    assert _lab(sid) == {"s-1": "not"} and _was(sid) == {}                # 你的留著，記的那個自動「是傷」作廢
    sid2 = real(root, T["b"], cands={"back": [SPOT()]})
    scan.label(sid2, "back", "s-1", "damage")
    store.update(sid2, lambda r: r.update(compare={"with": None, "faces": {}, "confirmed": {"back": ["s-1"]}}))
    _rerun(monkeypatch, sid2)
    assert _lab(sid2) == {}                                               # 還是自動的「是傷」：照舊收回


# ---------------------------------------------------------------- R1-1：rules/care.yaml 也不叫人拿手電筒

def test_r1_1_care_checks_do_not_ask_for_a_torch():
    from tcg_grader import care
    for key in ("relief", "dent"):
        e = care.load()[key]
        assert "手電筒" not in e["check"] and grade.FAINT_ASK in e["check"] and "肉眼看不出來" in e["check"], (key, e["check"])


# ---------------------------------------------------------------- R1-2：PSA 6、5 分的置中數字沒寫「大約」

def test_r1_2_the_approximate_sentence_only_where_the_threshold_is_7_or_better():
    say = lambda fl, bl=50.0: grade.CEN_APPROX_TEXT in result("20990101-000001-aa01", {"front": face(centering=cen(100 - fl)),
                                                                                       "back": face(centering=cen(100 - bl))})["verdict"]["predicted"]["basis"]
    assert say(72.0)                       # 6：差的那一條是 7 分的 70/30（PSA 寫「大約」）
    assert say(66.0)                       # 7：差的是 8 分的 65/35
    assert not say(80.0)                   # 門檻邊緣 5–6：6 分的 80/20 沒寫「大約」
    assert not say(82.0)                   # 5：差的是 6 分
    assert not say(90.0) and not say(50.0, 92.0)   # ≤4


# ---------------------------------------------------------------- R1-3：有閃膜的面，反光和閃膜分開講

def test_r1_3_a_partial_foil_face_names_the_sweep_and_the_foil_apart():
    f = face()
    f["sweep"] = {"ok": True, "frames_used": 64, "quality": {"frames_used": 64, "swept_fraction": 0.15, "foil_fraction": 0.70, "checkable_fraction": 0.1}}
    assert grade.sweep_partial(f)
    v = result("20990101-000001-aa01", {"front": f, "back": face()})["verdict"]
    texts = [r["text"] for r in v["reasons"]]
    assert "正面的掃光影片反光只掃過約 15%（加上閃膜約 70%，一共約 85%）：沒掃到的地方壓痕、指甲痕沒有檢查，重拍一段掃光影片（慢慢掃 3–5 秒）" in texts, texts
    g = face()
    g["sweep"] = {"ok": True, "frames_used": 64, "quality": {"frames_used": 64, "swept_fraction": 0.41, "checkable_fraction": 0.3}}
    assert any(t.startswith("正面的掃光影片反光只掃過約 41%：") for t in [r["text"] for r in result("20990101-000001-aa01", {"front": g, "back": face()})["verdict"]["reasons"]])


# ---------------------------------------------------------------- R1-4：「看不出來」那一處不和同一個位置的另一筆撞 key；別次按了「是傷」的照樣算

def test_r1_4_no_duplicate_site_keys_and_counted_follows_the_site():
    tl = lambda k: cand("t%d" % k, 1.2, 1.1, 20.0, where="TL")
    rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(), "back": face(cands=[tl(k)])}) for k in (1, 2)]
    for k, r in enumerate(rs, 1):
        _relabel(r, {"back": {"t%d" % k: "faint"}})
    m = grade.card_merge([(r["id"], r) for r in rs])
    keys = [s["key"] for s in m["sites"]]
    assert len(keys) == len(set(keys)), keys
    assert [f["key"] for f in m["faint_sites"]] == ["faint-back-TL"] and m["counts"]["faint"] == 1
    # 別次在同一處按了「是傷」（類別跟著變，_same_site 認不出來）：那一處是確定的，「看不出來」那一列講照樣算進去
    rel = lambda k: cand("r%d" % k, 30.0, 40.0, 3.0, where="surface", zone="surface", kind="污漬或小凹點，分不出來", source="sweep", **{"class": "unsure"})
    rs = [result("20990101-00000%d-aa0%d" % (k, k), {"front": face(), "back": face(cands=[rel(k)])}) for k in (1, 2)]
    _relabel(rs[0], {"back": {"r1": "faint"}})
    _relabel(rs[1], {"back": {"r2": "damage"}})
    m = grade.card_merge([(r["id"], r) for r in rs])
    keys = [s["key"] for s in m["sites"]]
    assert len(keys) == len(set(keys)), keys
    (fs,) = m["faint_sites"]
    site = next(s for s in m["sites"] if s["key"] == fs["key"][len("faint-"):])
    assert site["status"] == "decisive" and fs["counted"] is True and fs["text"] == grade.FAINT_SITE_KEPT_TEXT


# ---------------------------------------------------------------- R1-5：審查員活下來的突變

def test_r1_5_faint_on_a_decisive_corner_equals_no_label():
    # 第 12 輪 R12-1 改了這一條：以前「看不出來」在照片上清楚的角磨白上等於把它拿掉（第 10 輪的取捨）；
    # 現在「看不出來」蓋不過儀器確定的，等於沒標（標記記下來）。「不是」照舊拿掉
    tr = cand("c-TR", 62.0, 1.0, 9.0, where="TR")
    tl = cand("c-TL", 1.2, 1.1, 20.0, where="TL")
    with_tl = result("20990101-000001-aa01", {"front": face(), "back": face(cands=[tl, tr])})
    plain = result("20990101-000001-aa01", {"front": face(), "back": face(cands=[tl, tr])})
    gone = result("20990101-000001-aa01", {"front": face(), "back": face(cands=[tr])})
    v = _relabel(with_tl, {"back": {"c-TL": "faint"}})["verdict"]
    assert any(b["id"] == "c-TL" for b in v["blockers"])
    assert {k: v["predicted"][k] for k in PRED} == {k: plain["verdict"]["predicted"][k] for k in PRED}
    m, mp = grade.card_merge([(with_tl["id"], with_tl)]), grade.card_merge([(plain["id"], plain)])
    assert {k: m["predicted"][k] for k in PRED} == {k: mp["predicted"][k] for k in PRED}
    vn = _relabel(result("20990101-000001-aa01", {"front": face(), "back": face(cands=[tl, tr])}), {"back": {"c-TL": "not"}})["verdict"]
    assert {k: vn["predicted"][k] for k in PRED} == {k: gone["verdict"]["predicted"][k] for k in PRED}


def test_r1_5_faint_on_one_of_three_doubt_scans_counts_like_not():
    # 你看的是卡本身：一次掃描按了「不是」，整張卡那一處（DOUBT_AGAIN）就答過了；「看不出來」一樣（不算進任何「不是」不算的地方）
    def merged(lab):
        rs = _doubt_card(3)
        _relabel(rs[0], {"back": {"rej-1": lab}})
        return grade.card_merge([(r["id"], r) for r in rs])
    m, mn, m0 = merged("faint"), merged("not"), merged(None)
    assert {k: m["predicted"][k] for k in PRED} == {k: mn["predicted"][k] for k in PRED}
    assert {k: v for k, v in m["counts"].items() if k != "faint"} == {k: v for k, v in mn["counts"].items() if k != "faint"}
    assert m0["counts"]["suspect"] == m["counts"]["suspect"] + 1 and m["predicted"]["worst"] > m0["predicted"]["worst"]


def test_r1_5_a_clean_card_without_a_sweep_at_9_to_10_is_only_an_upper_limit():
    # 第 14 輪 L-1：以前這裡釘的是「9–10」（置中 9 或 10 還沒確定時照寫範圍）。壓痕沒檢查時「最少 9」沒有根據，
    # 而且同一張卡只要多一個沒判到的角就寫「最多 10」，兩種寫法講同一件事：一律寫最多 10，裡面的 low／high 照舊
    v = result("20990101-000001-aa01", {"front": face(sweep=False, centering=cen(54.8, sigma=0.2)), "back": face(sweep=False)})["verdict"]
    assert v["predicted"]["text"] == "最多 10" and (v["predicted"]["low"], v["predicted"]["high"]) == (9, 10)


def test_r1_5_r1_7_the_card_scope_line_uses_the_best_scan_of_each_face():
    def one(k, chk):
        r = result("20990101-00000%d-aa0%d" % (k, k), {"front": face(), "back": face()})
        for f in ("front", "back"):
            r["faces"][f]["sweep"] = {"ok": True, "frames_used": 64, "quality": {"frames_used": 64, "swept_fraction": 0.99, "checkable_fraction": chk[f]}}
        r["verdict"] = grade.verdict(r)
        return r
    a, b = one(1, {"front": 0.24, "back": 0.33}), one(2, {"front": 0.27, "back": 0.30})
    assert a["verdict"]["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：正面約 24%、背面約 33%"
    m = grade.card_merge([(a["id"], a), (b["id"], b)])
    assert m["dent_scope_text"] == "壓痕只查得到沒有圖案的地方：正面約 27%、背面約 33%"


# ---------------------------------------------------------------- R1-6：拿掉「置中＋印刷」疊加以後，置中 9 的其他格子

def test_r1_6_centring_9_with_more_print_sites_reads_the_print_range():
    nine = cen(left=42.0, top=50.0)                      # 58/42：置中只到 9
    st = lambda cs: A.judge({"front": A.face(centering=nine), "back": A.face(cs, centering=nine)}, {"back": {c["id"]: "print" for c in cs}})["verdict"]["predicted"]["text"]
    assert st([A.DOT("d0", 20.0)]) == "9"
    assert st([A.DOT("d%d" % k, 10.0 + 15 * k) for k in range(2)]) == "8–9"
    assert st([A.DOT("d%d" % k, 10.0 + 15 * k) for k in range(3)]) == "8–9"
    assert st([A.DOT("d", 20.0, 1.6, 1.6)]) == "8–9"
    assert st([A.DOT("d%d" % k, 10.0 + 12 * k) for k in range(4)]) == "7–8"


# ---------------------------------------------------------------- R2-4、R2-5：頁面認得「看不出來」、標了「看不出來」的不畫成明顯的傷

@needs_node
def test_r2_4_r2_5_page_faint_capability_and_strength():
    body = """
      const r = (l) => ({labels: {back: {x: l}}});
      const c = {id: 'x', class: 'damage', score: 99};
      return [faintOk({verdict: {}, label_values: ['damage', 'not', 'print', 'faint']}), faintOk({verdict: {}, label_values: ['damage', 'not', 'print']}),
              isStrong(r('faint'), 'back', c), isStrong(r(undefined), 'back', c)];"""
    assert run_js(["faintOk", "STRONG", "labelsOf", "isStrong"], body) == [True, False, False, True]


def test_r2_4_the_server_says_which_labels_it_takes(root):
    import phone_server
    sid = real(root, T["a"])
    out = phone_server.status(sid)
    assert out["state"] == "done" and out["result"]["label_values"] == ["damage", "not", "print", "faint"]


@needs_node
def test_r2_3_the_faint_help_does_not_claim_a_sweep_measurement():
    help_, note = run_js(["FAINT_HELP", "FAINT_NOTE"], "return [FAINT_HELP, FAINT_NOTE];")
    for t in (help_, note):
        assert "掃光" not in t and "肉眼看不出來" in t and "不算傷" in t, t


# ---------------------------------------------------------------- R3-1：查不到系列資料時不清掉存著的身分

def test_r3_1_a_degraded_lookup_keeps_the_stored_identity(db, monkeypatch):
    e = reference.fetch_card("xyp", "XY04", "XY04")
    stored = reference.card_identity(e, "picture", "XY04")
    assert stored["set_name"] == "XY Black Star Promos"
    bare = {k: e[k] for k in ("id", "name", "number", "source", "url", "file", "size")}   # 第 10 輪以前存的 index 筆：沒有身分欄位
    monkeypatch.setattr(reference, "REFS", reference.REFS.parent / "old")
    reference.REFS.mkdir()
    (reference.REFS / "index.json").write_text(json.dumps({"sylveon|xy04": bare}))
    monkeypatch.setattr(reference, "ONLINE", True)
    monkeypatch.setattr(reference, "_http", lambda url: (_ for _ in ()).throw(OSError("離線")))
    got = scan.card_identity({"name": "Sylveon", "number": "XY04"}, {"verified": True, "id": "xyp-XY04"}, "XY04", was=stored)
    assert got == stored
    assert reference.short_label(reference.with_note(got)) == "XY04 · XY Black Star Promos"


# ---------------------------------------------------------------- R3-2：有圖的卡名一樣、分不出來時不改用沒有圖的那一張

def test_r3_2_same_name_image_cards_block_the_image_less_one(db, monkeypatch):
    base = reference._http
    extra = [{"id": "sv1-110", "localId": "110", "name": "Umbreon ex", "image": "https://x/sv1/110"},
             {"id": "sv2-110", "localId": "110", "name": "Umbreon ex", "image": "https://x/sv2/110"}]
    monkeypatch.setattr(reference, "_http", lambda url: json.dumps(json.loads(base(url)) + extra).encode() if "?localId=110" in url else base(url))
    assert reference.fetch_reference("Umbreon ex", "110") is None


def test_r3_8_a_known_printed_code_keeps_only_that_sets_cards(db, monkeypatch):
    reference.fetch_reference("Umbreon ex", "MEP 110")                     # 先查過一次：refs/sets.json 認得 MEP
    (reference.REFS / "index.json").write_text("{}")
    base = reference._http
    extra = [{"id": "sv2-110", "localId": "110", "name": "Umbreon ex", "image": "https://x/sv2/110"}]
    monkeypatch.setattr(reference, "_http", lambda url: json.dumps(json.loads(base(url)) + extra).encode() if "?localId=110" in url else base(url))
    assert reference.fetch_reference("Umbreon ex", "MEP 110")["id"] == "mep-110"   # 只留 mep-*：別的系列有圖的同名卡不擋


# ---------------------------------------------------------------- R3-3：年份是本程式的註記給的，要講明

def test_r3_3_a_year_from_the_promo_note_is_marked(db):
    reference.fetch_reference("Umbreon ex", "MEP 110")
    ident = reference.with_note(reference.card_identity(reference.entry_by_id("mep-110"), "number+name", "MEP 110"))
    assert ident["year"] == 2026 and ident["year_by"] == "note"
    e = reference.fetch_card("me02.5", "238", "238/217")
    ident = reference.with_note(reference.card_identity(e, "picture", "238/217"))
    assert ident["year"] == 2026 and ident["year_by"] is None


# ---------------------------------------------------------------- R3-5：照片對得上、編號沒讀到的，不說成資料庫找不到

def test_r3_5_picture_matched_but_number_unread(db):
    e = reference.fetch_card("me02.5", "238", "238/217")
    got = scan.card_identity({"name": e["name"]}, {"verified": True, "id": e["id"]}, None)
    assert got["confirmed_by"] is None and got["unknown_why"] == "picture" and got["name"] == "Team Rocket's Mimikyu"


@needs_node
def test_r3_5_r3_3_the_identity_block_words():
    body = """
      const flat = (n) => (n == null ? '' : typeof n === 'string' ? n : Array.isArray(n) ? n.map(flat).join('') : flat(n.kids));
      return [flat(identityBox({identity: {name: 'Mon', number: '1', confirmed_by: null, unknown_why: 'picture'}})),
              flat(identityBox({identity: {name: 'Mon', number: '1', confirmed_by: null, unknown_why: 'offline'}})),
              flat(identityBox({identity: {name: 'Mon', number: '1', confirmed_by: null}})),
              flat(identityBox({identity: {name: 'Mon', number: '110', set_name: 'MEP Black Star Promos', confirmed_by: 'number+name', year: 2026, year_by: 'note'}}))];"""
    stubs = "const h = (tag, attrs, ...kids) => ({kids}); const numText = (t) => t;"
    pic, off, nf, note = run_js(["identityBox"], body, stubs)
    assert "是哪一次印刷不知道" in pic and "資料庫找不到" not in pic and "照片上讀到的卡名" not in pic
    assert "這次沒有連上資料庫查" in off and "資料庫找不到" not in off
    assert "資料庫找不到這張，版本不知道" in nf
    assert "2026（本程式自己加的註記，資料庫裡沒有）" in note


# ---------------------------------------------------------------- R3-8：整張卡的身分：照片確認的優先，同一種取最近的；編號差一個數字不算

def test_r3_8_card_identity_priority_and_number_name_strictness(db):
    pic = lambda n: dict(reference.unknown_identity("Mon", "1"), confirmed_by="picture", source_id="p%d" % n)
    num = lambda n: dict(reference.unknown_identity("Mon", "1"), confirmed_by="number+name", source_id="n%d" % n)
    c = {"name": "Mon"}
    assert cards._identity(c, [{"identity": pic(1)}, {"identity": num(2)}])["source_id"] == "p1"     # 照片的比較舊也優先
    assert cards._identity(c, [{"identity": pic(1)}, {"identity": pic(2)}])["source_id"] == "p2"     # 同一種取最近的
    assert cards._identity(c, [{"identity": num(1)}, {"identity": num(2)}])["source_id"] == "n2"
    reference.fetch_reference("Umbreon ex", "MEP 110")
    e = reference.entry_by_id("mep-110")
    assert reference.card_identity(e, "number+name", "MEP 170") is None                              # 1 和 7 常看錯：沒有圖可以比就不算
    assert reference.card_identity({k: v for k, v in e.items() if k != "set_id"}, "number+name", "MEP 110") is None   # 沒有系列資料核對不了


# ---------------------------------------------------------------- 驗收（最終檢查的 J6）：頁面把 status faint 的那一處分到自己一組

@needs_node
def test_final_j6_a_faint_site_goes_to_its_own_group_and_nowhere_else():
    body = """
      const g = siteGroups({sites: [{status: 'faint'}, {status: 'clean'}, {status: 'suspect'}]});
      return [g.faint.length, g.clean.length, g.maybe.length, g.sure.length + g.stain.length + g.unseen.length + g.ref.length + g.fold.length + g.print.length];"""
    assert run_js(["siteGroups"], body) == [1, 1, 1, 0]
