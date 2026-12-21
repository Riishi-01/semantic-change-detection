from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_assistant.chain import final_call, service
from ai_assistant.chain.cache import PromptCache
from ai_assistant.chain.final_call import (
    LLMConfig,
    LLMError,
    LLMNotConfigured,
    _chat_url,
    _delta_from_sse_data,
    model_candidates,
)
from ai_assistant.chain.input import (
    AOI_JSON_PATH,
    PROJECT_DETAILS,
    build_chat_messages,
    build_class_changes_messages,
    build_project_messages,
    build_suggestion_messages,
    build_summary_messages,
    format_fact_sheet,
    get_aoi,
    load_manifest,
)
from ai_assistant.precompute.build import build_aoi_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_aoi_manifest_matches_precompute_and_is_deterministic():
    if not (ROOT / "data" / "real_world_aoi" / "out_hyderabad" / "summary.json").exists():
        pytest.skip("raw AOI outputs are gitignored; rebuild check runs locally")
    on_disk = json.loads(AOI_JSON_PATH.read_text())
    rebuilt = build_aoi_manifest()
    assert on_disk == rebuilt
    assert on_disk["schemaVersion"] == 1
    assert on_disk["defaultAoi"] == "tukkuguda"
    assert on_disk["order"][0] == "tukkuguda"
    assert on_disk["order"][1:4] == ["satamrai", "kokapet", "sunnam"]
    assert len(on_disk["order"]) == 11
    assert set(on_disk["order"]) == set(on_disk["aois"].keys())

    payload = json.dumps(
        on_disk["aois"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert on_disk["version"] == hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    assert str(ROOT) not in AOI_JSON_PATH.read_text()


def test_aoi_facts_are_sorted_finite_and_complete():
    manifest = load_manifest()
    for aoi_id in manifest["order"]:
        aoi = manifest["aois"][aoi_id]
        meta = aoi["meta"]
        assert meta["dates"]["before"] and meta["dates"]["after"]
        assert meta["dates"]["before"] < meta["dates"]["after"]
        assert meta["areaHa"] > 0
        assert aoi["caveats"]
        for caveat in aoi["caveats"]:
            assert "out-of-domain" not in caveat.lower()
            assert "in-domain" not in caveat.lower()
        assert len(aoi["classAreas"]) == 11

        table = aoi["classTable"]
        assert table
        assert all(row["changeHa"] != 0 for row in table)
        changes = [abs(row["changeHa"]) for row in table]
        assert changes == sorted(changes, reverse=True)
        assert all(row["color"].startswith("#") for row in table)
        for row in table:
            assert abs(
                (row["afterHa"] - row["beforeHa"]) - row["changeHa"]
            ) <= 0.02
            assert abs((row["afterPct"] - row["beforePct"]) - row["changePct"]) <= 0.02

        counts = aoi["transitionMatrix"]["counts"]
        assert len(counts) == 11 and all(len(row) == 11 for row in counts)
        assert aoi["provenance"]["thresholds"] == {"tau1": 0.3, "cmin": 0.5}


def test_fact_sheet_is_compact_and_contains_key_numbers():
    sheet = format_fact_sheet(get_aoi("satamrai"))
    assert "Place: Satamrai, Shamshabad, Hyderabad" in sheet
    assert "Timeframe: 2020-03-29 → 2024-03-23" in sheet
    assert "Centre: 17.28008°N, 78.42986°E" in sheet
    assert "flagged 12.24%" in sheet
    assert "cropland" in sheet
    assert "predictions not ground truth" in sheet.lower()
    assert "groupLabel" not in sheet
    assert "Out-of-domain" not in sheet and "In-domain" not in sheet
    assert len(sheet) < 2500


def test_summary_messages_include_details_and_tone_rules():
    messages = build_summary_messages("satamrai")
    assert [m["role"] for m in messages] == ["system", "user"]
    system = messages[0]["content"]
    assert "PROJECT DETAILS" in system
    assert "AOI DETAILS" in system
    assert "Siamese U-Net" in system and "Semantic U-Net" in system
    assert "F1 0.5936" in system and "mIoU 0.524" in system
    assert "Satamrai" in system
    assert "Never mention precomputed data" in system
    assert "centre coordinates" in system.lower()
    assert "timeframe" in system.lower()
    assert "direct, calm, plain-language" in system.lower()


def test_class_changes_and_project_messages():
    class_messages = build_class_changes_messages("satamrai")
    assert [m["role"] for m in class_messages] == ["system", "user"]
    class_system = class_messages[0]["content"]
    assert "Satamrai" in class_system
    assert "AOI DETAILS" in class_system
    assert "biggest net class area changes" in class_system.lower()
    assert "Never mention precomputed data" in class_system

    project_one = build_project_messages()
    project_two = build_project_messages()
    assert project_one == project_two
    assert [m["role"] for m in project_one] == ["system", "user"]
    project_system = project_one[0]["content"]
    assert "PROJECT DETAILS" in project_system
    assert "PROJECT EXPLANATION BLUEPRINT" in project_system
    assert "AOI DETAILS:\n" not in project_system
    assert "Satamrai" not in project_system

    assert build_suggestion_messages("summary", "satamrai") == build_summary_messages("satamrai")
    assert build_suggestion_messages("class_changes", "satamrai") == class_messages
    assert build_suggestion_messages("project", "satamrai") == project_one
    with pytest.raises(ValueError):
        build_suggestion_messages("other", "satamrai")


def test_project_context_is_shared_across_aois():
    assert "Semantic change detection" in PROJECT_DETAILS
    assert "before → after" in PROJECT_DETAILS
    assert "bare soil → built-up" in PROJECT_DETAILS
    assert "Change detection" in PROJECT_DETAILS
    assert "Siamese U-Net" in PROJECT_DETAILS
    assert "Segmentation" in PROJECT_DETAILS
    assert "Semantic U-Net" in PROJECT_DETAILS
    assert "OSCD" in PROJECT_DETAILS
    assert "WorldCover 2020" in PROJECT_DETAILS
    assert "Dynamic World 300" in PROJECT_DETAILS
    assert "200 epochs" in PROJECT_DETAILS and "150 epochs" in PROJECT_DETAILS
    assert "F1 0.5936" in PROJECT_DETAILS
    assert "mIoU 0.524" in PROJECT_DETAILS
    assert "domain shift" in PROJECT_DETAILS.lower()
    assert "model-based predictions, not ground truth" in PROJECT_DETAILS.lower()
    for term in ("precomputed", "cache", "manifest", "fact sheet", "prompt"):
        assert term not in PROJECT_DETAILS.lower()

    sat = build_chat_messages("satamrai", [], prompt="Explain the project")[0]["content"]
    ams = build_chat_messages("amsterdam", [], prompt="Explain the project")[0]["content"]
    assert PROJECT_DETAILS in sat and PROJECT_DETAILS in ams
    assert "PROJECT EXPLANATION BLUEPRINT" in sat
    assert "5 short bullets" in sat
    assert "about 25–30 words each" in sat
    assert "do NOT add the active AOI" in sat
    assert "Answer directly without preamble" in sat
    assert "for this AOI or this place" in sat
    assert "Never invent places" in sat
    assert '"ambiguous", not "low-confidence"' in sat
    assert "cached summary" in sat
    sat_prefix, sat_aoi = sat.split("AOI DETAILS:", 1)
    ams_prefix, ams_aoi = ams.split("AOI DETAILS:", 1)
    assert sat_prefix == ams_prefix  # project context identical across AOIs
    assert sat_aoi != ams_aoi


def test_chat_messages_order_summary_and_prompt():
    messages = build_chat_messages(
        "satamrai",
        [{"role": "user", "content": "What changed most?"}],
        prompt="Explain ambiguous pixels",
        cached_summary="Cached brief.",
    )
    roles = [m["role"] for m in messages]
    assert roles == ["system", "assistant", "user", "user"]
    assert messages[1]["content"] == "Cached brief."
    assert messages[-1]["content"] == "Explain ambiguous pixels"
    assert "Cached brief." not in messages[0]["content"]


def test_chat_messages_prompt_not_duplicated_and_history_trimmed():
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
        for i in range(20)
    ]
    history.append({"role": "user", "content": "final question"})
    messages = build_chat_messages("satamrai", history, prompt="final question")
    assert messages[-1] == {"role": "user", "content": "final question"}
    assert sum(1 for m in messages if m["content"] == "final question") == 1
    assert len(messages) <= 12  # system + trimmed history
    assert messages[0]["role"] == "system"


def test_chat_messages_validation():
    with pytest.raises(KeyError):
        build_chat_messages("missing", [], prompt="hi")
    with pytest.raises(ValueError):
        build_chat_messages("satamrai", [], prompt="")
    with pytest.raises(KeyError):
        get_aoi("missing")


def test_prompt_cache_roundtrip_and_scope(tmp_path):
    path = tmp_path / "cache.json"
    cache = PromptCache(path)
    assert cache.get("v1", "summary", "satamrai") is None
    cache.set("v1", "summary", "satamrai", "brief")
    cache.set("v1", "class_changes", "satamrai", "classes")
    cache.set("v1", "project", "satamrai", "project text")
    assert cache.get("v1", "summary", "satamrai") == "brief"
    assert cache.get("v1", "class_changes", "satamrai") == "classes"
    assert cache.get("v1", "summary", "amsterdam") is None
    # Project explanation is global: same entry for every image.
    assert cache.get("v1", "project") == "project text"
    assert cache.get("v1", "project", "amsterdam") == "project text"
    assert cache.get("v2", "summary", "satamrai") is None
    assert cache.get("v2", "project") is None
    reloaded = PromptCache(path)
    assert reloaded.get("v1", "summary", "satamrai") == "brief"
    assert reloaded.get("v1", "project") == "project text"
    assert PromptCache.key("v1", "summary", "satamrai") == "v1:satamrai:summary"
    assert PromptCache.key("v1", "project", "satamrai") == "v1:project"


def test_final_call_helpers_and_env(monkeypatch):
    assert _chat_url("https://example.test/v1/") == "https://example.test/v1/chat/completions"
    assert (
        _chat_url("https://example.test/v1/chat/completions")
        == "https://example.test/v1/chat/completions"
    )
    assert _delta_from_sse_data("[DONE]") is None
    assert _delta_from_sse_data("not-json") is None
    assert _delta_from_sse_data(json.dumps({"choices": [{"delta": {"content": "Hi"}}]})) == "Hi"

    for key in (
        "AI_BASE_URL",
        "MINIMAX_BASE_URL",
        "OPENCODE_BASE_URL",
        "AI_API_KEY",
        "MINIMAX_API_KEY",
        "OPENCODE_API_KEY",
        "AI_MODEL",
        "MINIMAX_MODEL",
        "OPENCODE_MODEL",
        "AI_FALLBACK_MODEL",
        "MINIMAX_FALLBACK_MODEL",
        "OPENCODE_FALLBACK_MODEL",
        "AI_FALLBACK_BASE_URL",
        "AI_FALLBACK_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    empty = LLMConfig.from_env()
    assert not empty.configured
    assert empty.missing_fields() == ["AI_BASE_URL", "AI_API_KEY", "AI_MODEL"]

    monkeypatch.setenv("MINIMAX_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("MINIMAX_API_KEY", "secret")
    monkeypatch.setenv("OPENCODE_MODEL", "deepseek-test")
    cfg = LLMConfig.from_env()
    assert cfg.configured
    assert cfg.model == "deepseek-test"


def test_llm_config_reads_fallback_model(monkeypatch):
    for key in (
        "AI_BASE_URL",
        "MINIMAX_BASE_URL",
        "OPENCODE_BASE_URL",
        "AI_API_KEY",
        "MINIMAX_API_KEY",
        "OPENCODE_API_KEY",
        "AI_MODEL",
        "MINIMAX_MODEL",
        "OPENCODE_MODEL",
        "AI_FALLBACK_MODEL",
        "MINIMAX_FALLBACK_MODEL",
        "OPENCODE_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("AI_API_KEY", "secret")
    monkeypatch.setenv("AI_MODEL", "DeepSeek-Flash")
    monkeypatch.setenv("AI_FALLBACK_MODEL", "MiniMax-M3.1-Flash")
    cfg = LLMConfig.from_env()
    assert cfg.fallback_model == "MiniMax-M3.1-Flash"
    candidates = model_candidates(cfg)
    assert [c.model for c in candidates] == ["DeepSeek-Flash", "MiniMax-M3.1-Flash"]
    assert candidates[1].base_url == cfg.base_url
    assert candidates[1].api_key == cfg.api_key
    assert len(model_candidates(LLMConfig("https://example.test/v1", "k", "m"))) == 1


def test_complete_chat_completion_falls_back(monkeypatch):
    calls = []

    async def fake_complete(messages, config):
        calls.append(config.model)
        if config.model == "DeepSeek-Flash":
            raise LLMError("primary down")
        return "fallback answer"

    monkeypatch.setattr(final_call, "_complete_for_model", fake_complete)
    cfg = LLMConfig(
        "https://example.test/v1",
        "k",
        "DeepSeek-Flash",
        fallback_model="MiniMax-M3.1-Flash",
    )
    out = asyncio.run(
        final_call.complete_chat_completion([{"role": "user", "content": "hi"}], cfg)
    )
    assert out == "fallback answer"
    assert calls == ["DeepSeek-Flash", "MiniMax-M3.1-Flash"]


def test_complete_chat_completion_stops_on_primary_success(monkeypatch):
    calls = []

    async def fake_complete(messages, config):
        calls.append(config.model)
        return "primary answer"

    monkeypatch.setattr(final_call, "_complete_for_model", fake_complete)
    cfg = LLMConfig(
        "https://example.test/v1",
        "k",
        "DeepSeek-Flash",
        fallback_model="MiniMax-M3.1-Flash",
    )
    out = asyncio.run(
        final_call.complete_chat_completion([{"role": "user", "content": "hi"}], cfg)
    )
    assert out == "primary answer"
    assert calls == ["DeepSeek-Flash"]


def test_complete_retries_when_provider_omits_content_field(monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200
        text = ""

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                return FakeResponse(
                    {"choices": [{"message": {"role": "assistant", "reasoning_content": "..."}}]}
                )
            return FakeResponse(
                {"choices": [{"message": {"role": "assistant", "content": "answer"}}]}
            )

    monkeypatch.setattr(final_call.httpx, "AsyncClient", FakeClient)
    cfg = LLMConfig("https://example.test/v1", "k", "m")
    out = asyncio.run(
        final_call.complete_chat_completion([{"role": "user", "content": "hi"}], cfg)
    )
    assert out == "answer"
    assert len(calls) == 2


def test_stream_chat_completion_falls_back_when_primary_fails(monkeypatch):
    calls = []

    async def fake_stream(messages, config):
        calls.append(config.model)
        if config.model == "DeepSeek-Flash":
            raise LLMError("primary down")
        yield "fallback "
        yield "stream"

    monkeypatch.setattr(final_call, "_stream_for_model", fake_stream)
    cfg = LLMConfig(
        "https://example.test/v1",
        "k",
        "DeepSeek-Flash",
        fallback_model="MiniMax-M3.1-Flash",
    )

    async def collect():
        return [
            chunk
            async for chunk in final_call.stream_chat_completion(
                [{"role": "user", "content": "hi"}], cfg
            )
        ]

    assert asyncio.run(collect()) == ["fallback ", "stream"]
    assert calls == ["DeepSeek-Flash", "MiniMax-M3.1-Flash"]


def test_service_suggestion_once_then_cached(tmp_path, monkeypatch):
    calls = []
    brief = (
        "**Satamrai, Shamshabad, Hyderabad** · 17.2801°N, 78.4299°E · "
        "2020-03-29 → 2024-03-23.\n- Brief AOI summary."
    )

    async def fake_complete(messages, config):
        calls.append(messages)
        return brief

    monkeypatch.setattr(service, "complete_chat_completion", fake_complete)
    cache = PromptCache(tmp_path / "ai_prompt_cache.json")
    config = LLMConfig("https://example.test/v1", "k", "m")

    async def run():
        first = await service.get_suggestion("satamrai", "summary", cache=cache, config=config)
        second = await service.get_suggestion("satamrai", "summary", cache=cache, config=config)
        return first, second

    first, second = asyncio.run(run())
    assert first["kind"] == "summary"
    assert first["cached"] is False and first["text"] == brief
    assert second["cached"] is True and second["text"] == first["text"]
    assert len(calls) == 1
    assert calls[0][0]["role"] == "system"


def test_service_suggestion_kinds_cache_separately_and_project_is_global(
    tmp_path, monkeypatch
):
    calls = []
    summary_text = (
        "**Satamrai, Shamshabad, Hyderabad** · 17.2801°N, 78.4299°E · "
        "2020-03-29 → 2024-03-23.\n- Summary."
    )
    class_text = (
        "**Satamrai, Shamshabad, Hyderabad** · 17.2801°N, 78.4299°E · "
        "2020-03-29 → 2024-03-23.\n- Class changes."
    )
    project_text = "Project explanation (same for every image)."

    async def fake_complete(messages, config):
        system = messages[0]["content"]
        calls.append(system)
        if "AOI DETAILS:\n" not in system:
            return project_text
        if 'answer "biggest class changes"' in system.lower():
            return class_text
        return summary_text

    monkeypatch.setattr(service, "complete_chat_completion", fake_complete)
    cache = PromptCache(tmp_path / "ai_prompt_cache.json")
    config = LLMConfig("https://example.test/v1", "k", "m")

    async def run():
        summary = await service.get_suggestion("satamrai", "summary", cache=cache, config=config)
        classes = await service.get_suggestion(
            "satamrai", "class_changes", cache=cache, config=config
        )
        project_one = await service.get_suggestion(
            "satamrai", "project", cache=cache, config=config
        )
        project_two = await service.get_suggestion(
            "amsterdam", "project", cache=cache, config=config
        )
        summary_again = await service.get_suggestion(
            "satamrai", "summary", cache=cache, config=config
        )
        return summary, classes, project_one, project_two, summary_again

    summary, classes, project_one, project_two, summary_again = asyncio.run(run())
    assert summary["text"] == summary_text
    assert classes["text"] == class_text
    assert summary_again["cached"] is True
    assert summary["cached"] is False and classes["cached"] is False
    assert project_one["cached"] is False
    assert project_two["cached"] is True
    assert project_one["text"] == project_two["text"] == project_text
    assert len(calls) == 3  # summary, class changes, project (shared)
    project_system = calls[2]
    assert "Satamrai" not in project_system
    assert "AOI DETAILS:\n" not in project_system


def test_service_suggestion_enforces_place_coords_and_timeframe(tmp_path, monkeypatch):
    calls = []

    async def fake_complete(messages, config):
        calls.append(messages)
        return "Brief without context."

    monkeypatch.setattr(service, "complete_chat_completion", fake_complete)
    cache = PromptCache(tmp_path / "ai_prompt_cache.json")
    config = LLMConfig("https://example.test/v1", "k", "m")

    result = asyncio.run(
        service.get_suggestion("satamrai", "class_changes", cache=cache, config=config)
    )
    assert len(calls) == 2  # retried once
    text = result["text"]
    assert "Satamrai, Shamshabad, Hyderabad" in text
    assert "17.28008°N, 78.42986°E" in text
    assert "2020-03-29 → 2024-03-23" in text
    assert "Brief without context." in text


def test_service_suggestion_requires_config_and_valid_kind(tmp_path):
    cache = PromptCache(tmp_path / "ai_prompt_cache.json")
    config = LLMConfig("", "", "")

    with pytest.raises(LLMNotConfigured):
        asyncio.run(
            service.get_suggestion("satamrai", "summary", cache=cache, config=config)
        )
    with pytest.raises(LLMNotConfigured):
        asyncio.run(
            service.get_suggestion("satamrai", "project", cache=cache, config=config)
        )
    with pytest.raises(ValueError):
        asyncio.run(
            service.get_suggestion("satamrai", "other", cache=cache, config=config)
        )


def test_service_stream_chat_injects_cached_summary(tmp_path, monkeypatch):
    captured = {}

    async def fake_stream(messages, config):
        captured["messages"] = messages
        for delta in ("Short ", "reply."):
            yield delta

    monkeypatch.setattr(service, "stream_chat_completion", fake_stream)
    cache = PromptCache(tmp_path / "ai_prompt_cache.json")
    cache.set(service.manifest_version(), "summary", "satamrai", "Cached summary.")
    config = LLMConfig("https://example.test/v1", "k", "m")

    async def run():
        chunks = []
        async for delta in service.stream_chat(
            "satamrai",
            [{"role": "user", "content": "What changed most?"}],
            prompt="Why ambiguous?",
            cache=cache,
            config=config,
        ):
            chunks.append(delta)
        return chunks

    chunks = asyncio.run(run())
    assert chunks == ["Short ", "reply."]
    messages = captured["messages"]
    assert messages[0]["role"] == "system"
    assert any(m["role"] == "assistant" and m["content"] == "Cached summary." for m in messages)
    assert messages[-1] == {"role": "user", "content": "Why ambiguous?"}


def test_fastapi_endpoints(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ai_assistant import server

    service._cache.path = tmp_path / "ai_prompt_cache.json"
    service._cache.clear_memory()
    app_client = TestClient(server.app)

    health = app_client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["ok"] is True and body["aois"] == 11
    assert "fallbackModel" in body and isinstance(body["models"], list)
    assert app_client.get("/api/suggestion/missing/summary").status_code == 404
    assert app_client.get("/api/suggestion/satamrai/other").status_code == 422

    for key in (
        "AI_BASE_URL", "AI_API_KEY", "AI_MODEL",
        "AI_FALLBACK_MODEL", "AI_FALLBACK_BASE_URL", "AI_FALLBACK_API_KEY",
        "MINIMAX_BASE_URL", "MINIMAX_API_KEY", "MINIMAX_MODEL",
        "MINIMAX_FALLBACK_MODEL", "OPENCODE_BASE_URL", "OPENCODE_API_KEY",
        "OPENCODE_MODEL", "OPENCODE_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    assert app_client.get("/api/suggestion/satamrai/summary").status_code == 503
    assert app_client.get("/api/suggestion/satamrai/project").status_code == 503
    assert (
        app_client.post(
            "/api/chat", json={"aoiId": "satamrai", "history": [], "prompt": "hi"}
        ).status_code
        == 503
    )

    monkeypatch.setenv("AI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("AI_API_KEY", "test-key")
    monkeypatch.setenv("AI_MODEL", "test-model")
    monkeypatch.setenv("AI_FALLBACK_MODEL", "test-fallback")
    assert app_client.get("/api/health").json()["fallbackModel"] == "test-fallback"
    assert app_client.get("/api/health").json()["models"] == ["test-model", "test-fallback"]

    captured = {}

    async def fake_suggestion(aoi_id, kind):
        captured.setdefault("suggestions", []).append((aoi_id, kind))
        return {
            "aoiId": aoi_id,
            "kind": kind,
            "version": "v",
            "cached": True,
            "text": f"{kind} brief.",
        }

    async def fake_stream(aoi_id, history, prompt=None, **kwargs):
        captured["chat_prompt"] = prompt
        yield "Hello "
        yield "world"

    monkeypatch.setattr(server, "get_suggestion", fake_suggestion)
    monkeypatch.setattr(server, "stream_chat", fake_stream)

    for kind in ("summary", "class_changes", "project"):
        resp = app_client.get(f"/api/suggestion/satamrai/{kind}")
        assert resp.status_code == 200
        assert resp.json()["text"] == f"{kind} brief."
        assert resp.json()["kind"] == kind

    chat_resp = app_client.post(
        "/api/chat",
        json={
            "aoiId": "satamrai",
            "history": [{"role": "user", "content": "prior"}],
            "prompt": "hi",
        },
    )
    assert chat_resp.status_code == 200
    text = chat_resp.text
    assert "event: delta" in text
    assert '"Hello "' in text and '"world"' in text
    assert "event: done" in text
    assert captured["chat_prompt"] == "hi"
    assert captured["suggestions"] == [
        ("satamrai", "summary"),
        ("satamrai", "class_changes"),
        ("satamrai", "project"),
    ]


def test_worker_generated_data_is_in_sync():
    script = ROOT / "worker" / "scripts" / "sync_data.py"
    if not script.exists():
        pytest.skip("worker sync script is absent")
    result = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
