"""AI 第二意見：全部用假的供應者或假的 HTTP，不連網路、不花錢。
檢查：小圖怎麼切、一次最多送幾個、快取、回答怎麼解析，以及拒答、被截斷、斷線都變成 error 文字而不是例外。"""
import json
import re

import cv2
import httpx
import numpy as np
import pytest

import synth
from tcg_grader import aijudge, card

PPM = 24.0
SCENE = (2900, 2300)
SPECK = (31.0, 1.5)         # 上邊框中間畫一顆 0.5 mm 的白點


def cand(i, x, y, score, w=0.5, h=0.5, zone="border", where="top", kind="white speck"):
    return {"id": "c%d" % i, "x_mm": x, "y_mm": y, "w_mm": w, "h_mm": h, "zone": zone, "where": where,
            "kind": kind, "score": score}


@pytest.fixture(scope="module")
def shot():
    rng = np.random.default_rng(5)
    tex, al, _ = synth.make_texture([3.0, 3.0, 3.0, 3.0], synth.BACK, rng)
    cv2.circle(tex, (int(SPECK[0] * synth.TEX_PPM), int(SPECK[1] * synth.TEX_PPM)), int(0.25 * synth.TEX_PPM), (0.95, 0.95, 0.92), -1)
    img = synth.render(tex, al, rng, scene=SCENE, ppm=PPM, rot_deg=2.0, persp=0.005, blur=1.0, noise=0.008)
    return img, card.locate(img)


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(aijudge, "CACHE_DIR", tmp_path / "ai_cache")


class Fake:
    """每個被問到的編號都回 label；記下收到的東西。"""
    name = "fake"

    def __init__(self, label="damage", model="fake-1", text=None, error=None):
        self.model, self.label, self.text, self.error, self.calls = model, label, text, error, []

    def ready(self):
        return True, ""

    def send(self, system, items, schema):
        self.calls.append(items)
        if self.error:
            raise self.error
        asked = [int(n) for kind, v in items if kind == "text" for n in re.findall(r"Spot (\d+):", v)]
        text = self.text or json.dumps({"verdicts": [{"n": n, "label": self.label, "confidence": 0.8, "reason": "邊緣露出白色紙芯"}
                                                     for n in asked]})
        return {"text": text, "model": self.model, "input_tokens": 1000, "output_tokens": 200, "cost_usd": 0.008}


def decode(jpeg):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(float)


def test_views_are_small_card_only_and_show_the_mark(shot):
    img, loc = shot
    v = aijudge.build_views(img, loc, [cand(1, SPECK[0], SPECK[1], 9), cand(2, 62.0, 87.0, 5, zone="corner", where="BR")])
    ov, speck, corner = decode(v["overview"]), decode(v["crops"][0]), decode(v["crops"][1])
    assert ov.shape[:2] == (704, 504) and speck.shape[:2] == (392, 784) == corner.shape[:2]
    assert all(b"Exif" not in j for j in [v["overview"]] + v["crops"])
    assert aijudge.image_tokens(784, 392) == 392 and aijudge.image_tokens(504, 704) == 468
    assert 6.0 <= v["span_mm"][0] <= 7.0                           # 0.5 mm 的點 + 四周各 3 mm
    k = 392 / v["span_mm"][0]                                      # 小圖的 px/mm
    x, y = int(392 / 2), int((SPECK[1] + 2 * aijudge.MASK_OUT_MM) * k)     # 視窗被推進卡片內：白點在上緣往下約 2.3 mm
    left = speck[:, :392].mean(2)
    assert left[y - 4:y + 5, x - 4:x + 5].max() > left[y + 30:y + 60, x - 20:x + 20].mean() + 60    # 白點在預期的位置
    grey = corner[-12:, 392 - 12:392]                              # 左格的右下角 = 圓角外面 = 背景，要是灰的
    assert np.abs(grey - 255 * aijudge.GREY).max() < 12
    assert not np.array_equal(speck[:, :392], speck[:, 392:])      # 右格是加強過的


def test_only_top_candidates_are_sent(shot):
    img, loc = shot
    cands = [cand(i, 5.0 + 4 * i, 1.5, score=i) for i in range(12)]
    fake = Fake()
    out = aijudge.judge(img, loc, cands, face="back", max_candidates=3, provider=fake)
    assert out["error"] is None and out["provider"] == "fake"
    assert [v["id"] for v in out["verdicts"]] == ["c11", "c10", "c9"]
    assert sum(kind == "image" for kind, _ in fake.calls[0]) == 4          # 1 張總覽 + 3 張小圖，同一個請求
    assert len(fake.calls) == 1
    assert out["usage"] == {"input_tokens": 1000, "output_tokens": 200, "est_cost_usd": 0.008}
    assert out["estimate"]["n"] == 3
    text = " ".join(v for kind, v in fake.calls[0] if kind == "text")
    assert "Card face: back" in text and ".jpg" not in text.lower() and "/" not in text
    big = aijudge.judge(img, loc, cands, max_candidates=100, provider=Fake(model="fake-2"))
    assert len(big["verdicts"]) == len(cands) <= aijudge.HARD_MAX


def test_second_press_uses_cache(shot):
    img, loc = shot
    cands = [cand(1, SPECK[0], SPECK[1], 9), cand(2, 10.0, 86.5, 5, where="bottom")]
    fake = Fake()
    first = aijudge.judge(img, loc, cands, provider=fake)
    again = aijudge.judge(img, loc, cands, provider=fake)
    assert len(fake.calls) == 1                                            # 第二次沒有再送
    assert again["usage"] == {"input_tokens": 0, "output_tokens": 0, "est_cost_usd": 0.0}
    assert [v["cached"] for v in first["verdicts"]] == [False, False] and [v["cached"] for v in again["verdicts"]] == [True, True]
    strip = lambda r: [{k: v[k] for k in ("id", "label", "confidence", "reason")} for v in r["verdicts"]]
    assert strip(first) == strip(again)
    more = aijudge.judge(img, loc, cands + [cand(3, 50.0, 1.5, 1)], provider=fake)
    assert len(fake.calls) == 2 and sum(kind == "image" for kind, _ in fake.calls[1]) == 2     # 只補送新的那一個
    assert [v["cached"] for v in more["verdicts"]] == [True, True, False]
    other = Fake(model="fake-other")
    aijudge.judge(img, loc, cands, provider=other)
    assert len(other.calls) == 1                                           # 換模型不共用快取


def test_parsing_is_defensive(shot):
    img, loc = shot
    cands = [cand(1, SPECK[0], SPECK[1], 9), cand(2, 10.0, 86.5, 5), cand(3, 50.0, 1.5, 1)]
    reply = json.dumps({"verdicts": [{"n": 1, "label": "banana", "confidence": 7, "reason": " 看不清楚 "},
                                     {"n": 2, "label": "print", "confidence": -1, "reason": "是印刷的字"},
                                     {"n": 9, "label": "damage", "confidence": 1, "reason": "沒有這個編號"}]})
    fake = Fake(text=reply)
    out = aijudge.judge(img, loc, cands, provider=fake)
    a, b, c = out["verdicts"]
    assert out["error"] is None
    assert (a["label"], a["confidence"], a["reason"]) == ("unsure", 1.0, "看不清楚")
    assert (b["label"], b["confidence"]) == ("print", 0.0)
    assert c["id"] == "c3" and c["label"] == "unsure" and "沒有回答" in c["reason"]
    aijudge.judge(img, loc, cands, provider=fake)
    assert sum(kind == "image" for kind, _ in fake.calls[1]) == 2          # 沒答到的那一個沒有進快取，下次會再問

    bad = aijudge.judge(img, loc, cands, provider=Fake(text="抱歉，我看不出來", model="fake-bad"))
    assert bad["verdicts"] == [] and "格式不對" in bad["error"]


@pytest.mark.parametrize("error", [aijudge.ProviderError("AI 拒絕判斷這批圖片"), ConnectionError("network down"),
                                   RuntimeError("boom")])
def test_provider_failures_become_error_text(shot, error):
    img, loc = shot
    out = aijudge.judge(img, loc, [cand(1, SPECK[0], SPECK[1], 9)], provider=Fake(error=error))
    assert out["verdicts"] == [] and isinstance(out["error"], str) and out["error"]


def test_bad_inputs_do_not_raise(shot):
    img, loc = shot
    assert aijudge.judge(img, loc, [], provider=Fake())["verdicts"] == []
    assert aijudge.judge(img, {}, [cand(1, 5, 5, 1)], provider=Fake())["error"]
    assert "不認得" in aijudge.judge(img, loc, [cand(1, 5, 5, 1)], provider="gpt")["error"]


# ---------------------------------------------------------------- 真的 Claude 供應者，HTTP 換成假的

def claude_with(monkeypatch, handler):
    """Claude 供應者照常用官方 SDK，只把底下的 HTTP 換成 handler（不會連出去）。"""
    import anthropic
    real = anthropic.Anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: real(
        api_key="not-a-real-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)), **dict(kw, max_retries=0)))
    monkeypatch.delenv("TCG_AI_MODEL", raising=False)
    return aijudge.Claude()


def message(stop_reason="end_turn", text="", **extra):
    body = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "stop_reason": stop_reason,
            "stop_sequence": None, "content": [{"type": "text", "text": text}] if text else [],
            "usage": {"input_tokens": 5000, "output_tokens": 1000}}
    return httpx.Response(200, json=dict(body, **extra))


def test_claude_request_shape_and_cost(shot, monkeypatch):
    img, loc = shot
    seen = {}

    def handler(request):
        seen["url"], seen["beta"], seen["body"] = str(request.url), request.headers.get("anthropic-beta"), json.loads(request.content)
        return message(text=json.dumps({"verdicts": [{"n": 1, "label": "dust_or_fibre", "confidence": 0.7, "reason": "浮在表面的小白點"}]}))

    out = aijudge.judge(img, loc, [cand(1, SPECK[0], SPECK[1], 9)], face="back", provider=claude_with(monkeypatch, handler))
    body = seen["body"]
    assert out["error"] is None and out["verdicts"][0]["label"] == "dust_or_fibre"
    assert out["model"] == body["model"] == "claude-opus-5-5" and "/v1/messages" in seen["url"]
    assert body["output_config"]["effort"] == "medium" and body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default" and aijudge.FALLBACK_BETA in seen["beta"]
    assert "thinking" not in body and "temperature" not in body and len(body["messages"]) == 1
    kinds = [b["type"] for b in body["messages"][0]["content"]]
    assert kinds == ["text", "image", "text", "image"]                    # 總覽 + 1 個候選，都在同一個請求
    assert all(b["source"]["media_type"] == "image/jpeg" for b in body["messages"][0]["content"] if b["type"] == "image")
    assert out["usage"]["input_tokens"] == 5000 and out["usage"]["output_tokens"] == 1000
    assert out["usage"]["est_cost_usd"] == pytest.approx(5000 * 4e-6 + 1000 * 20e-6)       # 0.04 美元


@pytest.mark.parametrize("reply, words", [
    (lambda r: message("refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": None}), "拒絕"),
    (lambda r: message("max_tokens", text='{"verdicts": [{"n": 1, "lab'), "截斷"),
    (lambda r: httpx.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}), "ant auth login"),
    (lambda r: httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "Your credit balance is too low to access the Anthropic API."}}), "餘額"),
    (lambda r: httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}), "529"),
])
def test_claude_failures_become_error_text(shot, monkeypatch, reply, words):
    img, loc = shot
    out = aijudge.judge(img, loc, [cand(1, SPECK[0], SPECK[1], 9)], provider=claude_with(monkeypatch, reply))
    assert out["verdicts"] == [] and words in out["error"]
    if words in ("拒絕", "截斷"):                                           # 沒有結果，但 token 已經用掉：照實回報
        assert out["usage"]["output_tokens"] == 1000 and out["usage"]["est_cost_usd"] > 0


def test_claude_network_error_becomes_error_text(shot, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("no route", request=request)

    img, loc = shot
    out = aijudge.judge(img, loc, [cand(1, SPECK[0], SPECK[1], 9)], provider=claude_with(monkeypatch, handler))
    assert out["verdicts"] == [] and "連不上" in out["error"]


def test_available_reports_missing_login(monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID",
                 "TCG_AI_PROVIDER", "TCG_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))             # 空的設定資料夾 = 這台機器沒有登入
    a = aijudge.available()
    assert a["ok"] is False and a["provider"] == "claude" and a["model"] == "claude-opus-5-5" and "ant auth login" in a["reason"]
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")             # 有金鑰就算可以按（available 不送請求）
    assert aijudge.available()["ok"] is True
    monkeypatch.setenv("TCG_AI_PROVIDER", "gpt")
    assert aijudge.available()["ok"] is False


def test_estimate_before_sending():
    e = aijudge.estimate(8, "claude-opus-5-5")
    assert e["n"] == 8 and e["input_tokens"] >= 468 + 8 * 392
    assert 0.03 < e["est_cost_usd"] < 0.10 < e["max_cost_usd"] < 0.20
    assert aijudge.estimate(0, "claude-opus-5-5")["est_cost_usd"] == 0
    assert aijudge.estimate(99, "claude-opus-5-5")["n"] == aijudge.HARD_MAX
    assert aijudge.estimate(8, "gemma4:26b")["est_cost_usd"] == 0.0
    assert aijudge.estimate(8, "claude-some-future-model")["est_cost_usd"] is None


# ---------------------------------------------------------------- Ollama 供應者，HTTP 換成假的

def test_ollama_uses_installed_model_only(shot, monkeypatch):
    img, loc = shot
    posts = []

    def post(self, path, body, timeout):
        posts.append((path, body))
        if path == "/api/show":
            return {"capabilities": ["completion", "vision"]}
        return {"message": {"content": json.dumps({"verdicts": [{"n": 1, "label": "damage", "confidence": 0.85, "reason": "白點"}]})},
                "prompt_eval_count": 900, "eval_count": 60}

    monkeypatch.setattr(aijudge.Ollama, "_post", post)
    monkeypatch.delenv("TCG_AI_MODEL", raising=False)
    out = aijudge.judge(img, loc, [cand(1, SPECK[0], SPECK[1], 9)], provider="ollama")
    assert out["error"] is None and out["provider"] == "ollama" and out["usage"]["est_cost_usd"] == 0.0
    assert [p for p, _ in posts] == ["/api/show", "/api/chat"]             # 沒有 /api/pull：不下載模型
    chat = posts[1][1]
    assert chat["keep_alive"] == 0 and chat["stream"] is False and chat["format"] == aijudge.SCHEMA
    assert len(chat["messages"][1]["images"]) == 2

    monkeypatch.setattr(aijudge.Ollama, "_post", lambda self, path, body, timeout: {"capabilities": ["completion"]})
    assert "看不了圖片" in aijudge.judge(img, loc, [cand(1, 5, 5, 1)], provider="ollama")["error"]
