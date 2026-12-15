"""HedgedLLM -> SynapseKit Live telemetry tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from synapsekit.live import bus
from synapsekit.llm.base import BaseLLM, LLMConfig
from synapsekit.llm.hedging import HedgedLLM, HedgingConfig


class _FakeLLM(BaseLLM):
    def __init__(
        self,
        model: str,
        *,
        response: str = "ok",
        delay: float = 0.0,
        chunks: list[str] | None = None,
        fail: bool = False,
    ) -> None:
        super().__init__(LLMConfig(model=model, api_key="test-key", provider="fake"))
        self._response = response
        self._delay = delay
        self._chunks = chunks if chunks is not None else ["tok1", "tok2"]
        self._fail = fail

    async def generate(self, prompt: str, **kw: Any) -> str:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._fail:
            raise RuntimeError(f"{self.config.model} boom")
        return self._response

    async def generate_with_messages(self, messages: list[dict[str, Any]], **kw: Any) -> str:
        return await self.generate("messages", **kw)

    async def call_with_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return {"tool_calls": []}

    async def stream(self, prompt: str, **kw: Any) -> AsyncGenerator[str]:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._fail:
            raise RuntimeError(f"{self.config.model} stream boom")
        for chunk in self._chunks:
            yield chunk

    async def stream_with_messages(
        self, messages: list[dict[str, Any]], **kw: Any
    ) -> AsyncGenerator[str]:
        async for chunk in self.stream("messages", **kw):
            yield chunk

    async def aclose(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _live_bus():
    was = bus.enabled
    bus.enabled = True
    bus.clear()
    yield
    bus.enabled = was


async def test_fast_path_publishes_hedge_decision_without_prompt_text() -> None:
    hedged = HedgedLLM(
        HedgingConfig(
            primary=_FakeLLM("p-fast", response="SECRET_RESPONSE", delay=0.005),
            secondary=_FakeLLM("s-backup", response="backup", delay=0.005),
            hedge_delay=0.2,
        )
    )
    res = await hedged.generate("SECRET_PROMPT_DO_NOT_LEAK")
    assert res == "SECRET_RESPONSE"

    events = [e for e in bus.history() if e["kind"] == "hedge.decision"]
    assert len(events) == 1
    ev = events[0]
    assert ev["status"] == "ok"
    assert ev["duration_ms"] >= 0
    attrs = ev["attributes"]
    assert attrs["mode"] == "generate"
    assert attrs["hedged"] is False
    assert attrs["winner"] == "primary"
    assert "trigger_reason" not in attrs
    assert "latency_delta_ms" not in attrs
    assert attrs["hedge_rate"] == 0.0
    assert attrs["hedge_win_rate"] == 0.0
    serialized = str(ev)
    assert "SECRET_PROMPT_DO_NOT_LEAK" not in serialized
    assert "SECRET_RESPONSE" not in serialized


async def test_timeout_hedge_secondary_wins_publishes_decision_and_rates() -> None:
    hedged = HedgedLLM(
        HedgingConfig(
            primary=_FakeLLM("p-slow", response="slow", delay=0.25),
            secondary=_FakeLLM("s-fast", response="fast", delay=0.005),
            hedge_delay=0.02,
        )
    )
    assert await hedged.generate("hello") == "fast"

    events = [e for e in bus.history() if e["kind"] == "hedge.decision"]
    assert len(events) == 1
    attrs = events[0]["attributes"]
    assert events[0]["status"] == "ok"
    assert attrs["hedged"] is True
    assert attrs["trigger_reason"] == "timeout"
    assert attrs["winner"] == "secondary"
    assert attrs["latency_delta_ms"] >= 0
    assert attrs["hedge_rate"] == 1.0
    assert attrs["hedge_win_rate"] == 1.0


async def test_early_primary_error_publishes_primary_error_trigger() -> None:
    hedged = HedgedLLM(
        HedgingConfig(
            primary=_FakeLLM("p-err", fail=True, delay=0.005),
            secondary=_FakeLLM("s-ok", response="recovered", delay=0.005),
            hedge_delay=0.5,
        )
    )
    assert await hedged.generate("hello") == "recovered"

    events = [e for e in bus.history() if e["kind"] == "hedge.decision"]
    assert len(events) == 1
    attrs = events[0]["attributes"]
    assert attrs["hedged"] is True
    assert attrs["trigger_reason"] == "primary_error"
    assert attrs["winner"] == "secondary"


async def test_both_fail_publishes_error_status() -> None:
    hedged = HedgedLLM(
        HedgingConfig(
            primary=_FakeLLM("p-fail", fail=True, delay=0.005),
            secondary=_FakeLLM("s-fail", fail=True, delay=0.005),
            hedge_delay=0.1,
        )
    )
    with pytest.raises(RuntimeError):
        await hedged.generate("hello")

    events = [e for e in bus.history() if e["kind"] == "hedge.decision"]
    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert events[0]["attributes"]["hedged"] is True
    assert "winner" not in events[0]["attributes"]


async def test_streaming_timeout_publishes_stream_hedge_decision() -> None:
    hedged = HedgedLLM(
        HedgingConfig(
            primary=_FakeLLM("p-slow", chunks=["slow"], delay=0.25),
            secondary=_FakeLLM("s-fast", chunks=["fast", "-chunk"], delay=0.005),
            hedge_delay=0.02,
        )
    )
    out = [chunk async for chunk in hedged.stream("SECRET_STREAM_PROMPT")]
    assert "".join(out) == "fast-chunk"

    events = [e for e in bus.history() if e["kind"] == "hedge.decision"]
    assert len(events) == 1
    attrs = events[0]["attributes"]
    assert attrs["mode"] == "stream"
    assert attrs["hedged"] is True
    assert attrs["trigger_reason"] == "timeout"
    assert attrs["winner"] == "secondary"
    assert attrs["latency_delta_ms"] >= 0
    assert "SECRET_STREAM_PROMPT" not in str(events[0])


async def test_no_hedge_event_published_when_live_disabled() -> None:
    bus.enabled = False
    hedged = HedgedLLM(
        HedgingConfig(
            primary=_FakeLLM("p", response="ok", delay=0.005),
            secondary=_FakeLLM("s", response="ok", delay=0.005),
            hedge_delay=0.1,
        )
    )
    assert await hedged.generate("hello") == "ok"
    assert [e for e in bus.history() if e["kind"] == "hedge.decision"] == []


def test_dashboard_includes_hedge_icon_and_story_branch() -> None:
    dashboard = (
        Path(__file__).resolve().parents[2] / "src" / "synapsekit" / "live" / "dashboard.html"
    ).read_text(encoding="utf-8")
    assert '"hedge.decision":"🪂"' in dashboard
    assert 'k.indexOf("hedge")>-1' in dashboard
