"""Structured client deliverables written next to the PDFs in ``output/``.

- ``findings.csv``: every distinct finding with the three dimensions
  (significance, evidence, agreement), theme, investigation area, how the model
  produced it, cited source refs, and the recommended verification action.
- ``verification-tasks.json``: investigation tasks grouped by area, each with
  claim ids and MoyoMap node ids, ready to flag in MoyoMap.
- ``themes.json``: themes and subthemes with counts and open questions.
- ``citation-checks.csv``: every citation the fact-check opened, with outcome,
  quote, checker, and whether a human confirmed it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def write_client_exports(content: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    inventory = list(content.get("inventory") or [])
    if inventory:
        path = output_dir / "findings.csv"
        _write_csv(
            path,
            [
                "id", "claim", "significance", "evidence", "evidence_note", "agreement",
                "exposure_type", "retrieval_method", "verified_by", "assertion_kind",
                "models", "theme", "area", "produced", "citation_check", "source_refs",
                "contested", "verification_action", "map_claim", "map_url",
            ],
            [
                [
                    row.get("id"), row.get("claim"), row.get("significance"), row.get("evidence"),
                    row.get("evidence_note"), row.get("agreement"), row.get("exposure_type"),
                    row.get("retrieval_method"), row.get("verified_by"), row.get("assertion_kind"),
                    row.get("models"), row.get("theme"),
                    row.get("area"), row.get("knowledge"), row.get("citation_check"),
                    " ".join(row.get("source_refs") or []), "yes" if row.get("contested") else "",
                    row.get("action"), (row.get("live") or {}).get("number"), (row.get("live") or {}).get("href"),
                ]
                for row in inventory
            ],
        )
        out["findings_csv"] = path

    plan = (content.get("next_steps") or {}).get("snapshot") or {}
    tasks = list(plan.get("tasks") or [])
    if tasks:
        path = output_dir / "verification-tasks.json"
        path.write_text(
            json.dumps(
                {
                    "run_id": (content.get("meta") or {}).get("run_id"),
                    "topic": (content.get("meta") or {}).get("topic"),
                    "tasks": tasks,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out["verification_tasks"] = path

    themes = list((content.get("theme_map") or {}).get("rows") or [])
    if themes:
        path = output_dir / "themes.json"
        path.write_text(json.dumps(themes, indent=2, ensure_ascii=False), encoding="utf-8")
        out["themes_json"] = path

    checks = list((content.get("citation_checks_export") or []))
    if checks:
        path = output_dir / "citation-checks.csv"
        _write_csv(
            path,
            ["claim_id", "claim", "url", "outcome", "checked_by", "checker_model", "quote", "rationale"],
            [
                [
                    c.get("claim_id"), c.get("claim"), c.get("url"), c.get("outcome_label") or c.get("outcome"),
                    c.get("checked_by"), c.get("checker_model"), c.get("quote"), c.get("rationale"),
                ]
                for c in checks
            ],
        )
        out["citation_checks_csv"] = path
    return out
