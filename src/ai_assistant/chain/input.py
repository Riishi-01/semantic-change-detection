"""Input assembly: AOI facts + cached summary + scoped history + new prompt."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from ..prompt.templates import CHAT_SYSTEM, SUMMARY_SYSTEM, SUMMARY_USER

AOI_JSON_PATH = Path(__file__).resolve().parents[1] / "aoi.json"

MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_CHARS = 6000


def _signed(value: float, digits: int = 1, suffix: str = "") -> str:
    sign = "+" if value > 0 else "−" if value < 0 else ""
    return f"{sign}{abs(value):.{digits}f}{suffix}"


@lru_cache(maxsize=1)
def load_manifest() -> dict[str, Any]:
    return json.loads(AOI_JSON_PATH.read_text())


def manifest_version() -> str:
    return str(load_manifest().get("version", ""))


def get_aoi(aoi_id: str) -> dict[str, Any]:
    manifest = load_manifest()
    try:
        return manifest["aois"][aoi_id]
    except KeyError as exc:
        raise KeyError(f"Unknown AOI: {aoi_id}") from exc


def format_fact_sheet(aoi: dict[str, Any]) -> str:
    """Render the precomputed context as a compact, LLM-friendly fact sheet."""
    meta = aoi["meta"]
    change = aoi["change"]
    lat = meta["center"]["lat"]
    lon = meta["center"]["lon"]
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"

    lines = [
        f"AOI: {meta['name']} ({meta['groupLabel']}; tile {meta['tile']})",
        f"Dates: {meta['dates']['before']} → {meta['dates']['after']}",
        f"Centre: {abs(lat):.5f}°{ns}, {abs(lon):.5f}°{ew}; valid area: {meta['areaHa']:.1f} ha",
        (
            "Change: flagged {changed:.2f}% · confident {confident_ha:.1f} ha ({confident_pct:.2f}%) · "
            "ambiguous {ambiguous_ha:.1f} ha ({ambiguous_pct:.1f}% of flagged)"
        ).format(
            changed=change["changedPct"],
            confident_ha=change["confidentHa"],
            confident_pct=change["confidentPct"],
            ambiguous_ha=change["ambiguousHa"],
            ambiguous_pct=change["ambiguousPctOfChanged"],
        ),
        "Net class area change (full AOI, Stage-2 predicted, descending |change|):",
    ]
    for row in aoi["classTable"]:
        lines.append(
            "- {name}: {before:.1f} → {after:.1f} ha ({chg} ha, {pct} of AOI)".format(
                name=row["name"].replace("_", " "),
                before=row["beforeHa"],
                after=row["afterHa"],
                chg=_signed(row["changeHa"], 1),
                pct=_signed(row["changePct"], 2, "%"),
            )
        )

    top_to = ", ".join(
        f"{item['name'].replace('_', ' ')} {item['pct']:.1f}%"
        for item in aoi.get("topChangedClasses", [])
    )
    if top_to:
        lines.append(f"Top changed-to classes (share of flagged change): {top_to}")

    transitions = []
    for item in aoi.get("topTransitions", []):
        label = (
            f"{item['from'].replace('_', ' ')} → {item['to'].replace('_', ' ')}"
            + (" (same class)" if item["sameClass"] else "")
        )
        transitions.append(f"{label}: {item['areaHa']:.1f} ha ({item['sharePct']:.1f}%)")
    if transitions:
        lines.append("Top confident transitions: " + "; ".join(transitions))

    confidence = aoi.get("confidence", {})
    to_changed = confidence.get("to_changed")
    to_ambiguous = confidence.get("to_ambiguous")
    if to_changed or to_ambiguous:
        parts = []
        if to_changed:
            parts.append(
                f"changed median {to_changed['median']:.2f} (p10 {to_changed['p10']:.2f}, p90 {to_changed['p90']:.2f})"
            )
        if to_ambiguous:
            parts.append(f"ambiguous median {to_ambiguous['median']:.2f}")
        lines.append("Stage-2 confidence: " + "; ".join(parts))

    prov = aoi.get("provenance", {})
    thresholds = prov.get("thresholds", {})
    lines.append(
        "Pipeline: Stage-1 Siamese U-Net (tau1={tau1}) + Stage-2 semantic U-Net (cmin={cmin}); "
        "frozen models, composition rules; predictions not ground truth.".format(
            tau1=thresholds.get("tau1"),
            cmin=thresholds.get("cmin"),
        )
    )
    caveats = aoi.get("caveats", [])
    if caveats:
        lines.append("Caveats: " + " ".join(caveats))
    return "\n".join(lines)


def _normalize_history(history: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    result = []
    for item in history:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        result.append({"role": role, "content": content})
    return result


def _trim_history(
    messages: list[dict[str, str]],
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    trimmed = messages[-max_messages:]
    while len(trimmed) > 1 and sum(len(m["content"]) for m in trimmed) > max_chars:
        trimmed = trimmed[1:]
    return trimmed


def build_summary_messages(aoi_id: str) -> list[dict[str, str]]:
    aoi = get_aoi(aoi_id)
    system = f"{SUMMARY_SYSTEM}\n\nAOI FACTS:\n{format_fact_sheet(aoi)}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": SUMMARY_USER},
    ]


def build_chat_messages(
    aoi_id: str,
    history: Iterable[dict[str, Any]],
    prompt: str | None = None,
    cached_summary: str | None = None,
    *,
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Build OpenAI-compatible messages.

    ``history`` is the current-AOI conversation; if ``prompt`` is provided it is
    appended as the final user message (unless the history already ends with
    the identical user prompt). The cached summary is injected as the first
    assistant message when available and not already present.
    """
    aoi = get_aoi(aoi_id)
    system = f"{CHAT_SYSTEM}\n\nAOI FACTS:\n{format_fact_sheet(aoi)}"

    convo = _normalize_history(history)
    cleaned_prompt = (prompt or "").strip()
    if cleaned_prompt:
        if not (
            convo
            and convo[-1]["role"] == "user"
            and convo[-1]["content"] == cleaned_prompt
        ):
            convo.append({"role": "user", "content": cleaned_prompt})

    summary = (cached_summary or "").strip()
    if summary and not any(
        m["role"] == "assistant" and m["content"] == summary for m in convo
    ):
        convo = [{"role": "assistant", "content": summary}, *convo]

    if not convo:
        raise ValueError("At least one user prompt or history message is required")

    convo = _trim_history(convo, max_messages=max_messages, max_chars=max_chars)
    return [{"role": "system", "content": system}, *convo]
