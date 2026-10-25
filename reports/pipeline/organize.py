"""Build a tree_layout from scored claims. Does not rewrite report_data.json."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def english_section_title(title: str) -> str | None:
    """Section labels on the map stay English. A Japanese (or other) title is dropped."""
    from reports.pipeline.language import looks_like_english

    cleaned = " ".join((title or "").split())[:80]
    if not cleaned or not looks_like_english(cleaned):
        return None
    return cleaned

REPORTS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORGANIZE_PROMPT = REPORTS_ROOT / "prompts" / "organize_claims.md"
DEFAULT_TREE_PROMPT = REPORTS_ROOT / "prompts" / "tree_claims.md"
DEFAULT_PLACE_PROMPT = REPORTS_ROOT / "prompts" / "place_find_more.md"
DEFAULT_LABEL_PROMPT = REPORTS_ROOT / "prompts" / "label_claims.md"
DEFAULT_FILTER_PROMPT = REPORTS_ROOT / "prompts" / "filter_claims_by_theme.md"
DEFAULT_LAYOUT_PROMPT = REPORTS_ROOT / "prompts" / "layout_document_claims.md"
DEFAULT_SUBSECTION_PROMPT = REPORTS_ROOT / "prompts" / "subsection_claims.md"
REVIEW_LABELS = ("known", "known_to_be_wrong", "investigate", "not_relevant")
BATCH_SIZE = 40
# Gemini Flash spends most of a short completion budget on reasoning tokens;
# 800–1024 caps truncate mid-JSON (finish_reason=length) and wipe sections.
ORGANIZE_MAX_TOKENS = 4096


def finding_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """The same list ingest prefers: findings_all, otherwise findings."""
    rows = report.get("findings_all")
    if not isinstance(rows, list):
        rows = report.get("findings")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _claim_payload(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        claim_id = str(row.get("claim_id") or row.get("present_id") or "").strip()
        claim = " ".join(str(row.get("claim") or row.get("text") or "").split())
        if not claim_id or not claim or claim_id in seen:
            continue
        seen.add(claim_id)
        item: dict[str, Any] = {"claim_id": claim_id, "claim": claim[:500]}
        parent = str(row.get("parent_claim_id") or "").strip()
        if parent:
            item["parent_claim_id"] = parent
        if row.get("raw_start_line") is not None:
            item["raw_start_line"] = row.get("raw_start_line")
        payload.append(item)
    return payload


def _brief_claims(claims: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Claim id and text only, for prompts that should not see parent hints."""
    return [
        {"claim_id": str(row.get("claim_id") or ""), "claim": str(row.get("claim") or "")}
        for row in claims
        if str(row.get("claim_id") or "").strip()
    ]


def _load_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_sections(text: str, known_ids: set[str]) -> list[dict[str, Any]] | None:
    """Accept confident sections. None means the grouping must be discarded."""
    data = _load_json_object(text)
    if data is None or not isinstance(data.get("sections"), list):
        return None
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in data["sections"]:
        if not isinstance(item, dict):
            return None
        title = english_section_title(str(item.get("title") or ""))
        raw_ids = item.get("claim_ids")
        if raw_ids is None:
            raw_ids = item.get("claimIds")
        if not isinstance(raw_ids, list):
            return None
        if not title:
            continue
        claim_ids: list[str] = []
        for raw_id in raw_ids:
            claim_id = str(raw_id or "").strip()
            if not claim_id:
                return None
            if claim_id not in known_ids:
                continue
            if claim_id in seen or claim_id in claim_ids:
                return None
            claim_ids.append(claim_id)
        if len(claim_ids) < 2:
            continue
        seen.update(claim_ids)
        sections.append({"title": title, "claim_ids": claim_ids})
    return sections


def _has_cycle(parents: dict[str, str]) -> bool:
    """True when following parent links loops."""
    for start in parents:
        seen: set[str] = set()
        current = start
        while current in parents:
            if current in seen:
                return True
            seen.add(current)
            current = parents[current]
    return False


def parse_claim_parents(text: str, known_ids: set[str]) -> dict[str, str] | None:
    """Map child claim id → parent claim id. None means the payload was unusable."""
    data = _load_json_object(text)
    if data is None or not isinstance(data.get("parents"), list):
        return None
    parents: dict[str, str] = {}
    for item in data["parents"]:
        if not isinstance(item, dict):
            return None
        child = str(item.get("claim_id") or item.get("claimId") or "").strip()
        parent = str(
            item.get("parent_claim_id") or item.get("parentClaimId") or item.get("parent_id") or ""
        ).strip()
        if not child or not parent:
            return None
        if child not in known_ids or parent not in known_ids:
            continue
        if child == parent:
            return None
        if child in parents and parents[child] != parent:
            return None
        parents[child] = parent
    if _has_cycle(parents):
        return None
    return parents


def parse_review_labels(text: str, known_ids: set[str]) -> dict[str, str] | None:
    """Map claim id to one review label. None means the payload was unusable."""
    data = _load_json_object(text)
    if data is None or not isinstance(data.get("labels"), list):
        return None
    labels: dict[str, str] = {}
    for item in data["labels"]:
        if not isinstance(item, dict):
            continue
        claim_id = str(item.get("claim_id") or item.get("claimId") or "").strip()
        label = str(item.get("label") or "").strip().lower()
        if claim_id not in known_ids or claim_id in labels:
            continue
        if label not in REVIEW_LABELS:
            continue
        labels[claim_id] = label
    return labels


def _render_prompt(path: Path, claims: list[dict[str, str]]) -> str:
    template = path.read_text(encoding="utf-8")
    payload = json.dumps(claims, ensure_ascii=False)
    return template.replace("{{ claims_json }}", payload)


def _render_place_prompt(
    new_claims: list[dict[str, str]], existing_nodes: list[dict[str, Any]]
) -> str:
    template = DEFAULT_PLACE_PROMPT.read_text(encoding="utf-8")
    existing_payload = [
        {
            "claim_id": str(row.get("claim_id") or "").strip(),
            "claim": str(row.get("claim") or ""),
            "section": bool(row.get("section")),
        }
        for row in existing_nodes
        if str(row.get("claim_id") or "").strip()
    ]
    return template.replace(
        "{{ existing_json }}", json.dumps(existing_payload, ensure_ascii=False)
    ).replace("{{ claims_json }}", json.dumps(new_claims, ensure_ascii=False))


def anchor_nodes_from_prior_claims(prior: Any) -> list[dict[str, Any]]:
    """Compact existing graph nodes for attach-mode placement."""
    rows = prior if isinstance(prior, list) else []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        node_id = str(item.get("nodeId") or item.get("claim_id") or "").strip()
        claim = " ".join(str(item.get("claim") or "").split())
        if not node_id or not claim or node_id in seen:
            continue
        seen.add(node_id)
        depth_raw = item.get("depth")
        try:
            depth = int(depth_raw) if depth_raw is not None else 1
        except (TypeError, ValueError):
            depth = 1
        section = bool(item.get("section")) or node_id.startswith("section_")
        out.append(
            {
                "claim_id": node_id,
                "claim": claim[:500],
                "section": section,
                "depth": max(1, depth),
            }
        )
    return out


def parse_attach_parents(
    text: str, new_ids: set[str], known_ids: set[str]
) -> dict[str, str] | None:
    """Child→parent for new claims only. None means the payload was unusable."""
    data = _load_json_object(text)
    if data is None or not isinstance(data.get("parents"), list):
        return None
    parents: dict[str, str] = {}
    for item in data["parents"]:
        if not isinstance(item, dict):
            return None
        child = str(item.get("claim_id") or item.get("claimId") or "").strip()
        parent = str(
            item.get("parent_claim_id") or item.get("parentClaimId") or item.get("parent_id") or ""
        ).strip()
        if not child or not parent:
            return None
        if child not in new_ids:
            continue
        if parent not in known_ids:
            continue
        if child == parent:
            return None
        if child in parents and parents[child] != parent:
            return None
        parents[child] = parent
    if _has_cycle(parents):
        return None
    return parents


def organize_claims(claims: list[dict[str, str]], *, client: Any) -> list[dict[str, Any]]:
    """Return sections, or [] when the model output cannot be trusted."""
    if len(claims) < 2:
        return []
    known_ids = {row["claim_id"] for row in claims}
    sections: list[dict[str, Any]] = []
    try:
        for start in range(0, len(claims), BATCH_SIZE):
            batch = claims[start : start + BATCH_SIZE]
            if len(batch) < 2:
                continue
            text = client.complete(
                _render_prompt(DEFAULT_ORGANIZE_PROMPT, batch),
                max_tokens=ORGANIZE_MAX_TOKENS,
            )
            parsed = parse_sections(text or "", {row["claim_id"] for row in batch})
            if parsed is None:
                logger.warning(
                    "claim grouping discarded batch at offset %s (%s claims, %s chars); "
                    "likely truncated or invalid JSON",
                    start,
                    len(batch),
                    len(text or ""),
                )
                return []
            sections.extend(parsed)
    except Exception as exc:
        logger.warning("claim grouping failed: %s", exc)
        return []
    overlap: set[str] = set()
    kept: list[dict[str, Any]] = []
    for section in sections:
        ids = [claim_id for claim_id in section["claim_ids"] if claim_id in known_ids]
        if any(claim_id in overlap for claim_id in ids):
            return []
        if len(ids) < 2:
            continue
        overlap.update(ids)
        kept.append({"title": section["title"], "claim_ids": ids})
    return kept


def tree_claims(claims: list[dict[str, str]], *, client: Any) -> dict[str, str]:
    """Return child→parent claim ids, or {} when the model output cannot be trusted."""
    if len(claims) < 2:
        return {}
    known_ids = {row["claim_id"] for row in claims}
    parents: dict[str, str] = {}
    try:
        for start in range(0, len(claims), BATCH_SIZE):
            batch = claims[start : start + BATCH_SIZE]
            if len(batch) < 2:
                continue
            text = client.complete(
                _render_prompt(DEFAULT_TREE_PROMPT, batch),
                max_tokens=ORGANIZE_MAX_TOKENS,
            )
            parsed = parse_claim_parents(text or "", {row["claim_id"] for row in batch})
            if parsed is None:
                logger.warning(
                    "claim tree discarded batch at offset %s (%s claims, %s chars)",
                    start,
                    len(batch),
                    len(text or ""),
                )
                # Discard this batch only; keep earlier confident links.
                continue
            for child, parent in parsed.items():
                if child in parents and parents[child] != parent:
                    continue
                if child == parent or child not in known_ids or parent not in known_ids:
                    continue
                parents[child] = parent
                if _has_cycle(parents):
                    del parents[child]
    except Exception as exc:
        logger.warning("claim tree failed: %s", exc)
        return {}
    if _has_cycle(parents):
        return {}
    return parents


def place_find_more_claims(
    new_claims: list[dict[str, str]],
    existing_nodes: list[dict[str, Any]],
    *,
    client: Any,
) -> dict[str, str]:
    """Attach new claims to existing nodes or other new claims. {} if unusable."""
    if not new_claims:
        return {}
    new_ids = {row["claim_id"] for row in new_claims}
    known_ids = new_ids | {
        str(row.get("claim_id") or "").strip()
        for row in existing_nodes
        if str(row.get("claim_id") or "").strip()
    }
    if len(known_ids) < 2:
        return {}
    try:
        text = client.complete(
            _render_place_prompt(new_claims, existing_nodes),
            max_tokens=ORGANIZE_MAX_TOKENS,
        )
    except Exception as exc:
        logger.warning("find-more claim placement failed: %s", exc)
        return {}
    parsed = parse_attach_parents(text or "", new_ids, known_ids)
    if parsed is None:
        logger.warning("find-more claim placement discarded unusable JSON")
        return {}
    parents = dict(parsed)
    if _has_cycle(parents):
        return {}
    return parents


def _fallback_section_title(theme: str) -> str:
    title = " ".join((theme or "").split())
    return (title[:80] or "Related claims")


def parse_theme_filter(text: str, known_ids: set[str]) -> set[str] | None:
    """Kept claim ids. None means the payload was unusable."""
    data = _load_json_object(text)
    if data is None:
        return None
    keep = data.get("keep")
    drop = data.get("drop")
    if not isinstance(keep, list) or not isinstance(drop, list):
        return None
    kept: set[str] = set()
    dropped: set[str] = set()
    for raw in keep:
        claim_id = str(raw or "").strip()
        if claim_id in known_ids:
            kept.add(claim_id)
    for raw in drop:
        claim_id = str(raw or "").strip()
        if claim_id not in known_ids:
            continue
        if claim_id in kept:
            return None
        dropped.add(claim_id)
    for claim_id in known_ids:
        if claim_id not in dropped:
            kept.add(claim_id)
    return kept


def _render_filter_prompt(theme: str, claims: list[dict[str, str]]) -> str:
    template = DEFAULT_FILTER_PROMPT.read_text(encoding="utf-8")
    return template.replace("{{ theme }}", theme).replace(
        "{{ claims_json }}", json.dumps(claims, ensure_ascii=False)
    )


def filter_claims_for_theme(
    claims: list[dict[str, str]],
    theme: str,
    *,
    client: Any,
) -> set[str] | None:
    """Kept ids after a theme gate. None means the gate could not be trusted."""
    focus = " ".join((theme or "").split())
    if not claims or not focus:
        return None
    kept: set[str] = set()
    trusted = False
    for start in range(0, len(claims), BATCH_SIZE):
        batch = claims[start : start + BATCH_SIZE]
        batch_ids = {row["claim_id"] for row in batch}
        try:
            text = client.complete(
                _render_filter_prompt(focus, _brief_claims(batch)),
                max_tokens=ORGANIZE_MAX_TOKENS,
            )
        except Exception as exc:
            logger.warning("theme filter failed: %s", exc)
            kept.update(batch_ids)
            continue
        parsed = parse_theme_filter(text or "", batch_ids)
        if parsed is None:
            logger.warning(
                "theme filter discarded unusable JSON at offset %s (%s claims)",
                start,
                len(batch),
            )
            kept.update(batch_ids)
            continue
        trusted = True
        kept.update(parsed)
    if not trusted:
        return None
    return kept


def parse_document_layout(
    text: str, known_ids: set[str]
) -> tuple[list[dict[str, Any]], dict[str, str]] | None:
    """Sections plus one-step parents. None means the payload was unusable."""
    data = _load_json_object(text)
    if data is None or not isinstance(data.get("sections"), list):
        return None
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in data["sections"]:
        if not isinstance(item, dict):
            return None
        title = english_section_title(str(item.get("title") or ""))
        raw_ids = item.get("claim_ids")
        if raw_ids is None:
            raw_ids = item.get("claimIds")
        if not isinstance(raw_ids, list):
            return None
        if not title:
            continue
        claim_ids: list[str] = []
        for raw_id in raw_ids:
            claim_id = str(raw_id or "").strip()
            if not claim_id or claim_id not in known_ids:
                continue
            if claim_id in seen or claim_id in claim_ids:
                return None
            claim_ids.append(claim_id)
        if not claim_ids:
            continue
        seen.update(claim_ids)
        sections.append({"title": title, "claim_ids": claim_ids})
    parents_raw = data.get("parents")
    if parents_raw is None:
        parents_raw = []
    if not isinstance(parents_raw, list):
        return None
    section_of: dict[str, int] = {}
    for index, section in enumerate(sections):
        for claim_id in section["claim_ids"]:
            section_of[claim_id] = index
    parents: dict[str, str] = {}
    for item in parents_raw:
        if not isinstance(item, dict):
            return None
        child = str(item.get("claim_id") or item.get("claimId") or "").strip()
        parent = str(
            item.get("parent_claim_id") or item.get("parentClaimId") or item.get("parent_id") or ""
        ).strip()
        if not child or not parent:
            return None
        if child not in known_ids or parent not in known_ids or child == parent:
            continue
        if section_of.get(child) is None or section_of.get(child) != section_of.get(parent):
            continue
        if child in parents and parents[child] != parent:
            return None
        parents[child] = parent
    children = set(parents)
    parents = {child: parent for child, parent in parents.items() if parent not in children}
    if _has_cycle(parents):
        return None
    return sections, parents


def _render_layout_prompt(
    theme: str,
    claims: list[dict[str, str]],
    existing_section_titles: list[str],
) -> str:
    template = DEFAULT_LAYOUT_PROMPT.read_text(encoding="utf-8")
    return (
        template.replace("{{ theme }}", theme)
        .replace(
            "{{ existing_sections_json }}",
            json.dumps(existing_section_titles, ensure_ascii=False),
        )
        .replace("{{ claims_json }}", json.dumps(claims, ensure_ascii=False))
    )


def layout_document_claims(
    claims: list[dict[str, str]],
    theme: str,
    *,
    client: Any,
    existing_section_titles: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Every claim in one section, plus optional one-step parents."""
    focus = " ".join((theme or "").split()) or "Imported note"
    titles = [title for title in (existing_section_titles or []) if title]
    if not claims:
        return [], {}
    if len(claims) == 1:
        return (
            [{"title": _fallback_section_title(focus), "claim_ids": [claims[0]["claim_id"]]}],
            {},
        )
    sections: list[dict[str, Any]] = []
    parents: dict[str, str] = {}
    unplaced: list[str] = []
    known = {row["claim_id"] for row in claims}
    for start in range(0, len(claims), BATCH_SIZE):
        batch = claims[start : start + BATCH_SIZE]
        if len(batch) == 1:
            unplaced.append(batch[0]["claim_id"])
            continue
        try:
            text = client.complete(
                _render_layout_prompt(focus, batch, titles),
                max_tokens=ORGANIZE_MAX_TOKENS,
            )
        except Exception as exc:
            logger.warning("document layout failed: %s", exc)
            unplaced.extend(row["claim_id"] for row in batch)
            continue
        parsed = parse_document_layout(text or "", {row["claim_id"] for row in batch})
        if parsed is None:
            logger.warning(
                "document layout discarded batch at offset %s (%s claims)",
                start,
                len(batch),
            )
            unplaced.extend(row["claim_id"] for row in batch)
            continue
        batch_sections, batch_parents = parsed
        sections.extend(batch_sections)
        parents.update(batch_parents)
        placed = {claim_id for section in batch_sections for claim_id in section["claim_ids"]}
        unplaced.extend(row["claim_id"] for row in batch if row["claim_id"] not in placed)
    if unplaced:
        sections.append({"title": _fallback_section_title(focus), "claim_ids": unplaced})
    parents = {
        child: parent
        for child, parent in parents.items()
        if child in known and parent in known and child != parent
    }
    if _has_cycle(parents):
        parents = {}
    return sections, parents


def suggest_review_labels(claims: list[dict[str, str]], *, client: Any) -> dict[str, str]:
    """Return review labels. A failed batch leaves those claims unlabeled."""
    if not claims:
        return {}
    labels: dict[str, str] = {}
    for start in range(0, len(claims), BATCH_SIZE):
        batch = claims[start : start + BATCH_SIZE]
        try:
            text = client.complete(
                _render_prompt(DEFAULT_LABEL_PROMPT, _brief_claims(batch)),
                max_tokens=ORGANIZE_MAX_TOKENS,
            )
        except Exception as exc:
            logger.warning("review label suggestion failed: %s", exc)
            continue
        parsed = parse_review_labels(text or "", {row["claim_id"] for row in batch})
        if not parsed:
            logger.warning(
                "review labels empty for batch at offset %s (%s claims, %s chars)",
                start,
                len(batch),
                len(text or ""),
            )
            continue
        labels.update(parsed)
    return {claim_id: label for claim_id, label in labels.items() if label in REVIEW_LABELS}


ROOT_ID = "root"


def build_tree_layout(
    *,
    topic: str,
    claims: list[dict[str, str]],
    sections: list[dict[str, Any]],
    parents: dict[str, str],
    labels: dict[str, str],
    existing_depths: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build tree_layout.json. Parent and depth live on each node; no edges.

    Layer-1 nodes (sections and ungrouped claims) use parent=\"root\". Claim text
    stays on report_data.json. Existing graph ids may appear only as parents.
    """
    nested = {child for child, parent in parents.items() if child and parent and child != parent}
    section_of: dict[str, str] = {}
    nodes: list[dict[str, Any]] = []
    new_claim_ids = {
        str(row.get("claim_id") or "").strip()
        for row in claims
        if str(row.get("claim_id") or "").strip()
    }
    for index, section in enumerate(sections):
        section_id = f"section:{index}"
        title = english_section_title(str(section.get("title") or "")) or ""
        claim_ids = [
            str(claim_id).strip()
            for claim_id in (section.get("claim_ids") or [])
            if str(claim_id).strip()
        ]
        if not title:
            continue
        nodes.append(
            {
                "id": section_id,
                "kind": "section",
                "title": title,
                "parent": ROOT_ID,
                "depth": 1,
            }
        )
        for claim_id in claim_ids:
            if claim_id in nested:
                continue
            section_of[claim_id] = section_id

    section_ids = {str(node["id"]) for node in nodes}
    claim_parent: dict[str, str] = {}
    for row in claims:
        claim_id = str(row.get("claim_id") or "").strip()
        if not claim_id:
            continue
        parent = parents.get(claim_id) or ""
        if parent and parent != claim_id:
            claim_parent[claim_id] = parent
        elif claim_id in section_of:
            claim_parent[claim_id] = section_of[claim_id]
        else:
            claim_parent[claim_id] = ROOT_ID

    depth_of: dict[str, int] = {ROOT_ID: 0}
    for node in nodes:
        depth_of[str(node["id"])] = 1
    if existing_depths:
        for node_id, depth in existing_depths.items():
            key = str(node_id).strip()
            if not key or key in depth_of:
                continue
            try:
                depth_of[key] = max(1, int(depth))
            except (TypeError, ValueError):
                depth_of[key] = 1
    for parent in claim_parent.values():
        if parent in depth_of or parent == ROOT_ID:
            continue
        if parent in new_claim_ids or parent in section_ids:
            continue
        depth_of[parent] = 1

    pending = set(claim_parent)
    while pending:
        progressed = False
        for claim_id in list(pending):
            parent = claim_parent[claim_id]
            if parent not in depth_of:
                continue
            depth_of[claim_id] = depth_of[parent] + 1
            pending.remove(claim_id)
            progressed = True
        if progressed:
            continue
        for claim_id in pending:
            claim_parent[claim_id] = ROOT_ID
            depth_of[claim_id] = 1
        break

    for row in claims:
        claim_id = str(row.get("claim_id") or "").strip()
        if not claim_id:
            continue
        nodes.append(
            {
                "id": claim_id,
                "kind": "claim",
                "parent": claim_parent.get(claim_id, ROOT_ID),
                "depth": depth_of.get(claim_id, 1),
            }
        )

    return {
        "version": 1,
        "topic": topic,
        "root": ROOT_ID,
        "nodes": nodes,
        "review_labels": labels,
    }


def utility_organize_client() -> Any | None:
    """Hosted/local utility model used for sections, claim trees, and label hints."""
    try:
        from moyo.llm.utility import get_utility_llm

        return get_utility_llm()
    except Exception as exc:
        logger.warning("utility model unavailable for claim organization: %s", exc)
        return None


def apply_document_graph(
    run_dir: Path,
    *,
    auto_label: bool,
    client: Any | None = None,
    require_utility: bool = False,
    existing_nodes: list[dict[str, Any]] | None = None,
    attach: bool = False,
    stub_only: bool = False,
    theme: str | None = None,
    document_import: bool = False,
) -> None:
    """Write tree_layout.json from scored claims. Leaves report_data.json unchanged."""
    path = run_dir / "report_data.json"
    if not path.exists():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("could not read report_data.json: %s", exc)
        return
    if not isinstance(report, dict):
        return
    claims = _claim_payload(finding_rows(report))
    anchors = existing_nodes or []
    existing_depths: dict[str, int] = {}
    for row in anchors:
        key = str(row.get("claim_id") or "").strip()
        if not key:
            continue
        try:
            existing_depths[key] = max(1, int(row.get("depth") or 1))
        except (TypeError, ValueError):
            existing_depths[key] = 1
    if stub_only:
        layout = build_tree_layout(
            topic=str(report.get("topic") or ""),
            claims=claims,
            sections=[],
            parents={},
            labels={},
        )
        (run_dir / "tree_layout.json").write_text(
            json.dumps(layout, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return
    utility = client or utility_organize_client()
    needs_utility = len(claims) >= 2 or (attach and claims and anchors) or (
        document_import and bool(claims)
    )
    if require_utility and needs_utility and utility is None:
        raise RuntimeError("Utility LLM is required to build the claim-parent tree.")
    focus = " ".join((theme or "").split())
    theme_filtered = False
    kept_ids: list[str] | None = None
    if document_import and utility is not None and claims and focus:
        filtered = filter_claims_for_theme(claims, focus, client=utility)
        if filtered is None:
            logger.warning("theme filter unusable; keeping extracted claims")
        else:
            claims = [row for row in claims if row["claim_id"] in filtered]
            theme_filtered = True
            kept_ids = [row["claim_id"] for row in claims]
            if not claims:
                raise RuntimeError("No claims fit the import theme.")
    # Review labels do not depend on the layout, so that call runs alongside it.
    label_pool = ThreadPoolExecutor(max_workers=3)
    labels_future = (
        label_pool.submit(suggest_review_labels, claims, client=utility)
        if auto_label and utility is not None and claims
        else None
    )
    try:
        sections, parents, existing_depths = _layout_claims(
            claims,
            report=report,
            utility=utility,
            anchors=anchors,
            attach=attach,
            document_import=document_import,
            focus=focus,
            existing_depths=existing_depths,
            pool=label_pool,
        )
        labels = labels_future.result() if labels_future is not None else {}
    finally:
        label_pool.shutdown(wait=False, cancel_futures=True)
    layout = build_tree_layout(
        topic=str(report.get("topic") or ""),
        claims=claims,
        sections=sections,
        parents=parents,
        labels=labels,
        existing_depths=existing_depths or None,
    )
    if theme_filtered:
        layout["theme_filtered"] = True
        layout["kept_claim_ids"] = kept_ids or []
    (run_dir / "tree_layout.json").write_text(
        json.dumps(layout, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def target_first_layer_count(n: int) -> int:
    """How many claims sit on the first layer. Under 4, all of them do."""
    if n < 4:
        return n
    return (n + 2) // 4


def _source_order_key(row: dict[str, Any]) -> tuple[int, str]:
    try:
        line = int(row.get("raw_start_line") or 0)
    except (TypeError, ValueError):
        line = 0
    return (line, str(row.get("claim_id") or ""))


def flatten_claim_parents(parents: dict[str, str], known: set[str]) -> dict[str, str]:
    """One step only: every child points at the top lead, never at another child."""

    def ancestor(claim_id: str, seen: set[str]) -> str | None:
        parent = parents.get(claim_id, "")
        if not parent or parent == claim_id or parent not in known or claim_id in seen:
            return None
        seen.add(claim_id)
        higher = ancestor(parent, seen)
        return higher or parent

    flat: dict[str, str] = {}
    for claim_id in parents:
        if claim_id not in known:
            continue
        lead = ancestor(claim_id, set())
        if lead and lead != claim_id:
            flat[claim_id] = lead
    return flat


def _ordered_claim_ids(claims: list[dict[str, Any]]) -> list[str]:
    ordered = sorted(
        (row for row in claims if str(row.get("claim_id") or "").strip()),
        key=_source_order_key,
    )
    ids: list[str] = []
    seen: set[str] = set()
    for row in ordered:
        claim_id = str(row["claim_id"])
        if claim_id in seen:
            continue
        seen.add(claim_id)
        ids.append(claim_id)
    return ids


def _groups_from_parents(ordered_ids: list[str], parents: dict[str, str]) -> list[dict[str, Any]]:
    position = {claim_id: index for index, claim_id in enumerate(ordered_ids)}
    children: dict[str, list[str]] = {claim_id: [] for claim_id in ordered_ids}
    leads: list[str] = []
    for claim_id in ordered_ids:
        parent = parents.get(claim_id, "")
        if parent and parent in position and parent != claim_id:
            children[parent].append(claim_id)
        else:
            leads.append(claim_id)
    groups: list[dict[str, Any]] = []
    for lead in leads:
        members = [lead, *children.get(lead, [])]
        members.sort(key=lambda claim_id: position[claim_id])
        groups.append({"lead": lead, "members": members})
    return groups


def _order_groups(groups: list[dict[str, Any]], position: dict[str, int]) -> list[dict[str, Any]]:
    return sorted(groups, key=lambda group: min(position[claim_id] for claim_id in group["members"]))


def _merge_adjacent_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the adjacent pair with the smallest combined size. Keep the earlier lead."""
    best_index = 0
    best_size = len(groups[0]["members"]) + len(groups[1]["members"])
    for index in range(1, len(groups) - 1):
        size = len(groups[index]["members"]) + len(groups[index + 1]["members"])
        if size < best_size:
            best_index = index
            best_size = size
    left = groups[best_index]
    right = groups[best_index + 1]
    seen = set(left["members"])
    merged = {
        "lead": left["lead"],
        "members": list(left["members"]) + [claim_id for claim_id in right["members"] if claim_id not in seen],
    }
    return groups[:best_index] + [merged] + groups[best_index + 2 :]


def _split_largest_group(
    groups: list[dict[str, Any]], position: dict[str, int]
) -> list[dict[str, Any]] | None:
    """Split the largest group in source order. The new lead is the first claim of that slice."""
    index = max(range(len(groups)), key=lambda item: (len(groups[item]["members"]), -item))
    group = groups[index]
    ordered = sorted(group["members"], key=lambda claim_id: position[claim_id])
    if len(ordered) < 2:
        return None
    midpoint = len(ordered) // 2
    slices = (ordered[:midpoint], ordered[midpoint:])

    def lead_for(member_ids: list[str]) -> str:
        if group["lead"] in member_ids:
            return str(group["lead"])
        return member_ids[0]

    split = [
        {"lead": lead_for(member_ids), "members": member_ids}
        for member_ids in slices
        if member_ids
    ]
    return groups[:index] + split + groups[index + 1 :]


def _parents_from_groups(groups: list[dict[str, Any]]) -> dict[str, str]:
    parents: dict[str, str] = {}
    for group in groups:
        lead = str(group["lead"])
        for claim_id in group["members"]:
            if claim_id != lead:
                parents[str(claim_id)] = lead
    return parents


def balance_subsection_parents(
    claims: list[dict[str, Any]], parents: dict[str, str] | None = None
) -> dict[str, str]:
    """Child→lead links with about one lead per four claims, one level deep."""
    ordered_ids = _ordered_claim_ids(claims)
    count = len(ordered_ids)
    target = target_first_layer_count(count)
    if count == 0 or target == count:
        return {}
    known = set(ordered_ids)
    flat = flatten_claim_parents(parents or {}, known)
    position = {claim_id: index for index, claim_id in enumerate(ordered_ids)}
    groups = _order_groups(_groups_from_parents(ordered_ids, flat), position)
    guard = 0
    while len(groups) > target and len(groups) >= 2 and guard < count:
        groups = _merge_adjacent_groups(groups)
        guard += 1
    guard = 0
    while len(groups) < target and guard < count:
        split = _split_largest_group(groups, position)
        if split is None or len(split) == len(groups):
            break
        groups = _order_groups(split, position)
        guard += 1
    return _parents_from_groups(groups)


def parse_subsection_layout(text: str, known_ids: set[str]) -> dict[str, str] | None:
    """Child→lead links from a subsection payload. None means the payload was unusable."""
    data = _load_json_object(text)
    if data is None or not isinstance(data.get("subsections"), list):
        return None
    parents: dict[str, str] = {}
    seen: set[str] = set()
    for item in data["subsections"]:
        if not isinstance(item, dict):
            return None
        raw_ids = item.get("claim_ids")
        if raw_ids is None:
            raw_ids = item.get("claimIds")
        if not isinstance(raw_ids, list):
            return None
        claim_ids: list[str] = []
        for raw_id in raw_ids:
            claim_id = str(raw_id or "").strip()
            if not claim_id or claim_id not in known_ids:
                continue
            if claim_id in seen or claim_id in claim_ids:
                return None
            claim_ids.append(claim_id)
        if not claim_ids:
            continue
        lead = str(item.get("lead_claim_id") or item.get("leadClaimId") or "").strip()
        if lead not in claim_ids:
            lead = claim_ids[0]
        seen.update(claim_ids)
        for claim_id in claim_ids:
            if claim_id != lead:
                parents[claim_id] = lead
    if _has_cycle(parents):
        return None
    return parents


def _render_subsection_prompt(claims: list[dict[str, Any]]) -> str:
    template = DEFAULT_SUBSECTION_PROMPT.read_text(encoding="utf-8")
    ordered = sorted(claims, key=_source_order_key)
    return template.replace(
        "{{ claims_json }}",
        json.dumps(_brief_claims(ordered), ensure_ascii=False),
    )


def _hinted_parents(claims: list[dict[str, Any]]) -> dict[str, str]:
    known = {str(row.get("claim_id") or "").strip() for row in claims}
    known.discard("")
    parents: dict[str, str] = {}
    for row in claims:
        claim_id = str(row.get("claim_id") or "").strip()
        parent = str(row.get("parent_claim_id") or "").strip()
        if claim_id and parent and parent in known and parent != claim_id:
            parents[claim_id] = parent
    if _has_cycle(parents):
        return {}
    return parents


def subsection_parents(claims: list[dict[str, Any]], *, client: Any | None) -> dict[str, str]:
    """One-level subsection links. Missing model output still hits the size target."""
    hinted = _hinted_parents(claims)
    known = {str(row.get("claim_id") or "").strip() for row in claims}
    known.discard("")
    if not hinted and client is not None and len(known) >= 4:
        try:
            text = client.complete(
                _render_subsection_prompt(claims),
                max_tokens=ORGANIZE_MAX_TOKENS,
            )
        except Exception as exc:
            logger.warning("subsection layout failed: %s", exc)
            text = ""
        parsed = parse_subsection_layout(text or "", known)
        if parsed:
            hinted = parsed
        elif text:
            logger.warning("subsection layout discarded unusable JSON")
    return balance_subsection_parents(claims, hinted)


def _layout_claims(
    claims: list[dict[str, Any]],
    *,
    report: dict[str, Any],
    utility: Any,
    anchors: list[dict[str, Any]],
    attach: bool,
    document_import: bool,
    focus: str,
    existing_depths: dict[str, int],
    pool: ThreadPoolExecutor,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    """Subsection claim parents for ``apply_document_graph``. No section cards.

    Scans and document imports share this shape. Find-more still attaches to
    existing nodes; only claims that do not attach are subsection-balanced.
    """
    del report, document_import, focus, pool
    if attach and utility is not None and claims and anchors:
        parents = place_find_more_claims(_brief_claims(claims), anchors, client=utility)
        nested = set(parents)
        leftovers = [row for row in claims if row["claim_id"] not in nested]
        extra = subsection_parents(leftovers, client=utility)
        for child, parent in extra.items():
            if child not in parents:
                parents[child] = parent
        return [], parents, existing_depths
    parents = subsection_parents(claims, client=utility)
    return [], parents, {}
