from __future__ import annotations

import json
import re
from html import unescape
from typing import Any


_NONE_LITERALS = {"", "none", "n/a", "na", "null", "not applicable"}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", unescape(str(value))).strip()


def _clean_optional(value: Any) -> str:
    text = _clean(value)
    return "" if text.lower() in _NONE_LITERALS else text


def _normalize_direction(value: Any) -> str:
    text = _clean(value).lower()
    if text in {"increase", "increases", "increased", "higher", "up"}:
        return "increase"
    if text in {"decrease", "decreases", "decreased", "lower", "down"}:
        return "decrease"
    return "none"


def _normalize_items(
    claims: list[dict[str, Any]], edits: list[dict[str, Any]]
) -> dict[str, list[dict[str, str]]]:
    normalized_claims = []
    seen_claims = set()
    for claim in claims:
        operation = _clean_optional(claim.get("operation"))
        target = _clean_optional(claim.get("target"))
        prop = _clean_optional(claim.get("property")) or "none"
        direction = _normalize_direction(claim.get("direction"))
        if operation or target or prop != "none" or direction != "none":
            item = {
                "operation": operation,
                "target": target,
                "property": prop,
                "direction": direction,
            }
            key = tuple(value.lower() for value in item.values())
            if key not in seen_claims:
                normalized_claims.append(item)
                seen_claims.add(key)

    normalized_edits = []
    seen_edits = set()
    for edit in edits:
        operation = _clean_optional(edit.get("operation"))
        target = _clean_optional(edit.get("target"))
        if operation or target:
            item = {"operation": operation, "target": target}
            key = tuple(value.lower() for value in item.values())
            if key not in seen_edits:
                normalized_edits.append(item)
                seen_edits.add(key)

    return {"claims": normalized_claims, "edits": normalized_edits}


def parse_json_output(text: str) -> dict[str, list[dict[str, str]]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("JSON extractor output is not an object")
    claims = data.get("claims") or []
    edits = data.get("edits") or data.get("final_edits") or []
    if not isinstance(claims, list) or not isinstance(edits, list):
        raise ValueError("JSON extractor output has invalid claims/edits")
    return _normalize_items(
        [item for item in claims if isinstance(item, dict)],
        [item for item in edits if isinstance(item, dict)],
    )


def _child_text_lxml(node: Any, name: str) -> str:
    child = node.find(name)
    if child is None:
        return ""
    return "".join(child.itertext())


def parse_xml_tolerant(text: str) -> dict[str, list[dict[str, str]]]:
    raw = text or ""
    if not raw.strip():
        return {"claims": [], "edits": []}
    try:
        from lxml import etree
    except ImportError as exc:
        raise RuntimeError("lxml is not installed") from exc

    parser = etree.XMLParser(recover=True, resolve_entities=False)
    wrapped = f"<root>{raw}</root>".encode("utf-8", errors="ignore")
    root = etree.fromstring(wrapped, parser=parser)
    claims = []
    for node in root.findall(".//claim"):
        claims.append(
            {
                "operation": _child_text_lxml(node, "operation"),
                "target": _child_text_lxml(node, "target"),
                "property": _child_text_lxml(node, "property"),
                "direction": _child_text_lxml(node, "direction"),
            }
        )
    edits = []
    for node in root.findall(".//edit"):
        edits.append(
            {
                "operation": _child_text_lxml(node, "operation"),
                "target": _child_text_lxml(node, "target"),
            }
        )
    return _normalize_items(claims, edits)


def parse_xml_regex(text: str) -> dict[str, list[dict[str, str]]]:
    raw = text or ""
    claims = []
    claim_blocks = re.findall(
        r"<claim\b[^>]*>(.*?)</claim>", raw, flags=re.DOTALL | re.IGNORECASE
    )
    for block in claim_blocks:
        claims.append(
            {
                "operation": _tag_value(block, "operation"),
                "target": _tag_value(block, "target"),
                "property": _tag_value(block, "property"),
                "direction": _tag_value(block, "direction"),
            }
        )

    edits = []
    edit_blocks = re.findall(
        r"<edit\b[^>]*>(.*?)</edit>", raw, flags=re.DOTALL | re.IGNORECASE
    )
    for block in edit_blocks:
        edits.append(
            {
                "operation": _tag_value(block, "operation"),
                "target": _tag_value(block, "target"),
            }
        )
    return _normalize_items(claims, edits)


def _tag_value(block: str, tag: str) -> str:
    match = re.search(
        rf"<{tag}\b[^>]*>(.*?)</{tag}>", block, flags=re.DOTALL | re.IGNORECASE
    )
    return match.group(1) if match else ""


def parse_extractor_output(
    text: str, output_format: str = "xml"
) -> dict[str, list[dict[str, str]]]:
    if output_format == "json":
        return parse_json_output(text)

    if output_format != "xml":
        raise ValueError(f"unknown extractor output format: {output_format}")

    try:
        parsed = parse_xml_tolerant(text)
        if parsed["claims"] or parsed["edits"]:
            return parsed
    except Exception:
        pass
    return parse_xml_regex(text)
