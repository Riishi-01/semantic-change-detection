"""Input assembly: AOI facts + cached summary + scoped history + new prompt."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from ..prompt.templates import (
    CHAT_SYSTEM,
    CLASS_CHANGES_SYSTEM,
    CLASS_CHANGES_USER,
    PROJECT_USER,
    SUMMARY_SYSTEM,
    SUMMARY_USER,
)

AOI_JSON_PATH = Path(__file__).resolve().parents[1] / "aoi.json"

MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_CHARS = 6000

# Static project context, shared by every AOI. Kept separate from the per-AOI
# facts so the assistant can explain the model, training and evaluation even
# when the active imagery changes.
PROJECT_DETAILS = """Semantic change detection — change detection and segmentation model (two-stage Sentinel-2 pipeline; same for every AOI).

PURPOSE
- Input: co-registered Sentinel-2 L2A pair, T1 earlier and T2 later, 4 bands [B2, B3, B4, B8], 10 m, 256×256 working tiles.
- Task: per-pixel semantic change detection — flag which pixels changed between T1 and T2, then label what changed into what (predicted before → after class, e.g. bare soil → built-up). Pixels flagged as changed but below the Stage-2 confidence cutoff are ambiguous.
- Output: uint8 state raster — 0 unchanged; 1..11 changed to class (WorldCover index + 1); 12 ambiguous; 255 nodata.

MODELS
- Stage 1 — Change detection (Siamese U-Net, 9.81 M params): shared encoder on T1 and T2 (widths 32-64-128-256, bottleneck 512), features concatenated at every skip and the bottleneck, decoder outputs 1 change logit. Inference: 9-model ensemble (3 folds × 3 seeds) + 8× TTA at threshold τ1 = 0.30.
- Stage 2 — Segmentation (Semantic U-Net, 7.85 M params): skip-connected U-Net with the same 4-level shape, outputs 11 WorldCover class logits; frozen seed-2 checkpoint (s2), confidence cutoff cmin = 0.5. It runs on T1 and T2 to predict before → after classes and never sees the Stage-1 mask.
- Stage 3 — Composition (deterministic, no learning): mask 0 → state 0 unchanged; mask 1 and confidence ≥ 0.5 → state 1..11 changed to class; mask 1 and confidence < 0.5 → state 12 ambiguous; nodata → 255.
- Why U-Net: low inference cost; fully convolutional and size-agnostic; four pooling levels halve spatial size (2⁴ = 16), so tiles are 256×256 (2⁸) at stride 128 (50% overlap), edges reflection-padded to a multiple of 16, and overlapping probabilities blended with Hann weights.

DATA AND TRAINING
- Stage 1: OSCD (Onera Satellite Change Detection; 24 cities, official 14 train / 10 test, 3-fold city-grouped CV), 200 epochs, batch 8 pairs, 1,024 crops/epoch, 0.5 BCE + 0.5 Dice.
- Stage 2: ESA WorldCover 2020 + Sentinel-2 (tiles 32ULV, 32ULU; 3,020 patches: 2,105 train / 458 val / 457 test; 11 classes, 8 present), 150 epochs, batch 16, 0.3 cross-entropy + 0.7 soft Dice.
- Optimization: AdamW lr 3e-4; 3 seeds each; one RTX 4090, 1 h 22 min, about $3.

EVALUATION
- Stage 1: OSCD official test (10 cities) F1 0.5936, IoU 0.4221, AP 0.6359; out-of-fold (14 train cities) F1 0.3894, IoU 0.2418.
- Stage 2: held-out test mIoU 0.524 ± 0.004, support mIoU 0.788 (classes with ≥ 0.5% of pixels), pixel accuracy 0.916.
- Stage 2 external: Dynamic World 300 (49 scenes → 196 patches, 9-class remap, never trained on) tiled mIoU 0.2676 ± 0.0091, pixel accuracy 0.539 — reflects domain shift.
- Caveats: model-based predictions, not ground truth; AOI outputs are qualitative; rare/absent classes (snow, mangroves, moss; weak bare sparse and herbaceous wetland) are unreliable."""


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
    """Render the AOI context as a compact, LLM-friendly details sheet."""
    meta = aoi["meta"]
    change = aoi["change"]
    lat = meta["center"]["lat"]
    lon = meta["center"]["lon"]
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"

    lines = [
        f"Place: {meta['name']} (tile {meta['tile']})",
        f"Timeframe: {meta['dates']['before']} → {meta['dates']['after']}",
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


def _system_content(instructions: str, aoi: dict[str, Any]) -> str:
    return (
        f"{instructions}\n\nPROJECT DETAILS:\n{PROJECT_DETAILS}\n\n"
        f"AOI DETAILS:\n{format_fact_sheet(aoi)}"
    )


def build_summary_messages(aoi_id: str) -> list[dict[str, str]]:
    aoi = get_aoi(aoi_id)
    return [
        {"role": "system", "content": _system_content(SUMMARY_SYSTEM, aoi)},
        {"role": "user", "content": SUMMARY_USER},
    ]


def build_class_changes_messages(aoi_id: str) -> list[dict[str, str]]:
    aoi = get_aoi(aoi_id)
    return [
        {"role": "system", "content": _system_content(CLASS_CHANGES_SYSTEM, aoi)},
        {"role": "user", "content": CLASS_CHANGES_USER},
    ]


def build_project_messages() -> list[dict[str, str]]:
    """General project explanation — identical for every AOI (no AOI details)."""
    return [
        {
            "role": "system",
            "content": f"{CHAT_SYSTEM}\n\nPROJECT DETAILS:\n{PROJECT_DETAILS}",
        },
        {"role": "user", "content": PROJECT_USER},
    ]


def build_suggestion_messages(
    kind: str, aoi_id: str | None = None
) -> list[dict[str, str]]:
    if kind == "project":
        return build_project_messages()
    if not aoi_id:
        raise ValueError("An AOI id is required for this suggestion kind")
    if kind == "summary":
        return build_summary_messages(aoi_id)
    if kind == "class_changes":
        return build_class_changes_messages(aoi_id)
    raise ValueError(f"Unknown suggestion kind: {kind}")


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
    system = _system_content(CHAT_SYSTEM, aoi)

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
