"""Grouping and review-label parsing for document imports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reports.pipeline.documents import document_to_text
from reports.pipeline.organize import (
    apply_document_graph,
    balance_subsection_parents,
    build_tree_layout,
    filter_claims_for_theme,
    layout_document_claims,
    organize_claims,
    parse_attach_parents,
    parse_claim_parents,
    parse_document_layout,
    parse_review_labels,
    parse_sections,
    parse_subsection_layout,
    parse_theme_filter,
    subsection_parents,
    suggest_review_labels,
    target_first_layer_count,
    tree_claims,
)


KNOWN = {"C0001", "C0002", "C0003", "C0004"}


def test_confident_section_is_kept_and_singleton_is_dropped():
    text = json.dumps(
        {
            "sections": [
                {"title": "Bank accounts", "claim_ids": ["C0001", "C0004"]},
                {"title": "Lone date", "claim_ids": ["C0002"]},
            ]
        }
    )
    assert parse_sections(text, KNOWN) == [
        {"title": "Bank accounts", "claim_ids": ["C0001", "C0004"]}
    ]


def test_non_english_section_titles_are_dropped():
    text = json.dumps(
        {
            "sections": [
                {"title": "資金調達", "claim_ids": ["C0001", "C0004"]},
                {"title": "자금", "claim_ids": ["C0001", "C0002"]},
                {"title": "融资", "claim_ids": ["C0001", "C0003"]},
                {"title": "Финансы", "claim_ids": ["C0002", "C0004"]},
                {"title": "Bank accounts", "claim_ids": ["C0002", "C0003"]},
            ]
        }
    )
    assert parse_sections(text, KNOWN) == [
        {"title": "Bank accounts", "claim_ids": ["C0002", "C0003"]}
    ]


def test_overlap_rejects_the_grouping():
    text = json.dumps(
        {
            "sections": [
                {"title": "One", "claim_ids": ["C0001", "C0002"]},
                {"title": "Two", "claim_ids": ["C0002", "C0003"]},
            ]
        }
    )
    assert parse_sections(text, KNOWN) is None


def test_bad_json_falls_back_to_no_sections():
    assert parse_sections("not json", KNOWN) is None
    assert organize_claims(
        [
            {"claim_id": "C0001", "claim": "Acme opened an office."},
            {"claim_id": "C0002", "claim": "Acme hired a treasurer."},
        ],
        client=type("Boom", (), {"complete": staticmethod(lambda _prompt, **_kw: "{")})(),
    ) == []


def test_claim_parents_accept_confident_links_and_reject_cycles():
    text = json.dumps(
        {
            "parents": [
                {"claim_id": "C0002", "parent_claim_id": "C0001"},
                {"claim_id": "C0003", "parent_claim_id": "C0002"},
            ]
        }
    )
    assert parse_claim_parents(text, KNOWN) == {"C0002": "C0001", "C0003": "C0002"}
    assert (
        parse_claim_parents(
            json.dumps(
                {
                    "parents": [
                        {"claim_id": "C0001", "parent_claim_id": "C0002"},
                        {"claim_id": "C0002", "parent_claim_id": "C0001"},
                    ]
                }
            ),
            KNOWN,
        )
        is None
    )
    assert (
        parse_claim_parents(
            json.dumps({"parents": [{"claim_id": "C0001", "parent_claim_id": "C0001"}]}),
            KNOWN,
        )
        is None
    )


def test_parse_attach_parents_keeps_new_children_only():
    text = json.dumps(
        {
            "parents": [
                {"claim_id": "C0001", "parent_claim_id": "claim_office"},
                {"claim_id": "claim_office", "parent_claim_id": "C0001"},
            ]
        }
    )
    assert parse_attach_parents(text, {"C0001"}, {"C0001", "claim_office"}) == {
        "C0001": "claim_office"
    }


def test_tree_claims_skips_bad_batches():
    assert (
        tree_claims(
            [
                {"claim_id": "C0001", "claim": "Acme opened an office."},
                {"claim_id": "C0002", "claim": "The office is in Cayman."},
            ],
            client=type("Boom", (), {"complete": staticmethod(lambda _prompt, **_kw: "{")})(),
        )
        == {}
    )


def test_review_labels_skip_useful_and_unknowns():
    text = json.dumps(
        {
            "labels": [
                {"claim_id": "C0001", "label": "investigate"},
                {"claim_id": "C0002", "label": "useful"},
                {"claim_id": "C9999", "label": "known"},
            ]
        }
    )
    assert parse_review_labels(text, KNOWN) == {"C0001": "investigate"}


def test_apply_document_graph_requires_utility_when_requested(tmp_path: Path, monkeypatch):
    report = {
        "findings_all": [
            {"claim_id": "C0001", "claim": "Acme exists."},
            {"claim_id": "C0002", "claim": "Acme hired a treasurer."},
        ]
    }
    path = tmp_path / "report_data.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(
        "reports.pipeline.organize.utility_organize_client",
        lambda: None,
    )
    with pytest.raises(RuntimeError, match="Utility LLM"):
        apply_document_graph(tmp_path, auto_label=False, require_utility=True)


def test_apply_document_graph_keeps_claims_when_grouping_fails(tmp_path: Path):
    report = {
        "findings_all": [
            {"claim_id": "C0001", "claim": "Acme exists."},
            {"claim_id": "C0002", "claim": "Acme hired a treasurer."},
        ]
    }
    path = tmp_path / "report_data.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    class Boom:
        def complete(self, _prompt: str, **_kw: object) -> str:
            raise RuntimeError("model down")

    apply_document_graph(tmp_path, auto_label=True, client=Boom())
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["findings_all"] == report["findings_all"]
    assert "sections" not in saved
    assert "claim_parents" not in saved
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    assert "edges" not in layout
    assert "sections" not in layout
    assert "claim_parents" not in layout
    by_id = {node["id"]: node for node in layout["nodes"]}
    assert by_id["C0001"]["parent"] == "root"
    assert by_id["C0001"]["depth"] == 1
    assert by_id["C0002"]["parent"] == "root"
    assert by_id["C0002"]["depth"] == 1
    assert layout["review_labels"] == {}


def test_apply_document_graph_keeps_a_short_list_on_the_first_layer(tmp_path: Path):
    report = {
        "findings_all": [
            {"claim_id": "C0001", "claim": "Acme opened a Bank of China account."},
            {"claim_id": "C0002", "claim": "The account held $100,000."},
            {"claim_id": "C0003", "claim": "Acme sponsored a race."},
        ]
    }
    path = tmp_path / "report_data.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    class Scripted:
        def complete(self, prompt: str, **_kw: object) -> str:
            if "Suggest a review label" in prompt:
                return json.dumps(
                    {
                        "labels": [
                            {"claim_id": "C0003", "label": "not_relevant"},
                            {"claim_id": "C0001", "label": "useful"},
                        ]
                    }
                )
            raise AssertionError(prompt[:80])

    apply_document_graph(tmp_path, auto_label=False, client=Scripted())
    unlabeled = json.loads(path.read_text(encoding="utf-8"))
    assert unlabeled["findings_all"] == report["findings_all"]
    assert "sections" not in unlabeled
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    assert "edges" not in layout
    assert not any(node.get("kind") == "section" for node in layout["nodes"])
    by_id = {node["id"]: node for node in layout["nodes"]}
    assert by_id["C0001"]["parent"] == "root"
    assert by_id["C0001"]["depth"] == 1
    assert by_id["C0002"]["parent"] == "root"
    assert by_id["C0002"]["depth"] == 1
    assert by_id["C0003"]["parent"] == "root"
    assert by_id["C0003"]["depth"] == 1
    assert layout["review_labels"] == {}

    apply_document_graph(tmp_path, auto_label=True, client=Scripted())
    still_unlabeled = json.loads(path.read_text(encoding="utf-8"))
    assert still_unlabeled["findings_all"] == report["findings_all"]
    labeled_layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    assert labeled_layout["review_labels"] == {"C0003": "not_relevant"}
    assert (
        suggest_review_labels(
            [{"claim_id": "C0001", "claim": "A fact."}],
            client=type(
                "UsefulOnly",
                (),
                {
                    "complete": staticmethod(
                        lambda _prompt, **_kw: json.dumps(
                            {"labels": [{"claim_id": "C0001", "label": "useful"}]}
                        )
                    )
                },
            )(),
        )
        == {}
    )


def test_apply_document_graph_stub_only_skips_utility(tmp_path: Path):
    report = {
        "topic": "Acme",
        "findings_all": [
            {"claim_id": "C0001", "claim": "Acme exists."},
            {"claim_id": "C0002", "claim": "Acme hired a treasurer."},
        ],
    }
    (tmp_path / "report_data.json").write_text(json.dumps(report), encoding="utf-8")

    class Boom:
        def complete(self, _prompt: str, **_kw: object) -> str:
            raise AssertionError("investigate stub must not call the utility LLM")

    apply_document_graph(tmp_path, auto_label=False, client=Boom(), stub_only=True)
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in layout["nodes"]}
    assert by_id["C0001"]["parent"] == "root"
    assert by_id["C0002"]["parent"] == "root"
    assert layout["review_labels"] == {}


def test_apply_document_graph_attach_mode_links_to_existing_nodes(tmp_path: Path):
    from reports.pipeline.organize import anchor_nodes_from_prior_claims, place_find_more_claims

    report = {
        "topic": "Acme",
        "findings_all": [
            {"claim_id": "C0001", "claim": "The Cayman office opened in March."},
            {"claim_id": "C0002", "claim": "Acme also hired a treasurer."},
            {"claim_id": "C0003", "claim": "A related payroll vendor was paid."},
        ],
    }
    (tmp_path / "report_data.json").write_text(json.dumps(report), encoding="utf-8")
    existing = [
        {
            "nodeId": "section_bank",
            "claim": "Banking",
            "section": True,
            "depth": 1,
            "parentId": "topic_1",
        },
        {
            "nodeId": "claim_office",
            "claim": "Acme opened an office in Cayman.",
            "section": False,
            "depth": 2,
            "parentId": "section_bank",
        },
    ]

    class Scripted:
        def complete(self, prompt: str, **_kw: object) -> str:
            if "Existing map nodes" in prompt or "newly found" in prompt:
                return json.dumps(
                    {"parents": [{"claim_id": "C0001", "parent_claim_id": "claim_office"}]}
                )
            raise AssertionError(prompt[:80])

    apply_document_graph(
        tmp_path,
        auto_label=False,
        client=Scripted(),
        attach=True,
        existing_nodes=anchor_nodes_from_prior_claims(existing),
    )
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in layout["nodes"]}
    assert "claim_office" not in by_id
    assert "section_bank" not in by_id
    assert by_id["C0001"]["parent"] == "claim_office"
    assert by_id["C0001"]["depth"] == 3
    assert by_id["C0002"]["parent"] == "root"
    assert by_id["C0002"]["depth"] == 1
    assert by_id["C0003"]["parent"] == "root"
    assert by_id["C0003"]["depth"] == 1
    assert not any(node.get("kind") == "section" for node in layout["nodes"])
    assert (
        place_find_more_claims(
            [{"claim_id": "C0001", "claim": "New fact."}],
            [{"claim_id": "claim_office", "claim": "Old fact.", "section": False}],
            client=type("Boom", (), {"complete": staticmethod(lambda _prompt, **_kw: "{")})(),
        )
        == {}
    )


def test_parse_theme_filter_keeps_omissions_and_rejects_conflicts():
    assert parse_theme_filter(
        json.dumps({"keep": ["C0001"], "drop": ["C0002"]}),
        KNOWN,
    ) == {"C0001", "C0003", "C0004"}
    assert parse_theme_filter(
        json.dumps({"keep": ["C0001"], "drop": ["C0001"]}),
        KNOWN,
    ) is None


def test_parse_document_layout_is_one_step_inside_a_section():
    text = json.dumps(
        {
            "sections": [
                {"title": "Bank account", "claim_ids": ["C0001", "C0002", "C0003"]},
            ],
            "parents": [
                {"claim_id": "C0002", "parent_claim_id": "C0001"},
                {"claim_id": "C0003", "parent_claim_id": "C0002"},
            ],
        }
    )
    sections, parents = parse_document_layout(text, KNOWN) or ([], {})
    assert sections == [{"title": "Bank account", "claim_ids": ["C0001", "C0002", "C0003"]}]
    assert parents == {"C0002": "C0001"}


def test_document_import_drops_off_theme_claims_before_layout(tmp_path: Path):
    report = {
        "topic": "Acme",
        "findings_all": [
            {"claim_id": "C0001", "claim": "Acme opened a bank account."},
            {"claim_id": "C0002", "claim": "The account held $100,000."},
            {"claim_id": "C0003", "claim": "A bakery sold bread downtown."},
        ],
    }
    path = tmp_path / "report_data.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    class Scripted:
        def complete(self, prompt: str, **_kw: object) -> str:
            if "Keep claims that bear on one theme" in prompt:
                return json.dumps({"keep": ["C0001", "C0002"], "drop": ["C0003"]})
            raise AssertionError(prompt[:80])

    apply_document_graph(
        tmp_path,
        auto_label=False,
        client=Scripted(),
        document_import=True,
        theme="Acme banking",
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["findings_all"] == report["findings_all"]
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    assert layout["theme_filtered"] is True
    assert layout["kept_claim_ids"] == ["C0001", "C0002"]
    by_id = {node["id"]: node for node in layout["nodes"]}
    assert "C0003" not in by_id
    assert by_id["C0001"]["parent"] == "root"
    assert by_id["C0001"]["depth"] == 1
    assert by_id["C0002"]["parent"] == "root"
    assert by_id["C0002"]["depth"] == 1
    assert not any(node.get("kind") == "section" for node in layout["nodes"])


def test_document_import_fails_when_nothing_fits_the_theme(tmp_path: Path):
    report = {
        "findings_all": [
            {"claim_id": "C0001", "claim": "A bakery sold bread."},
            {"claim_id": "C0002", "claim": "The oven was new."},
        ]
    }
    (tmp_path / "report_data.json").write_text(json.dumps(report), encoding="utf-8")

    class DropAll:
        def complete(self, prompt: str, **_kw: object) -> str:
            if "Keep claims that bear on one theme" in prompt:
                return json.dumps({"keep": [], "drop": ["C0001", "C0002"]})
            raise AssertionError("layout must not run when the theme gate drops every claim")

    with pytest.raises(RuntimeError, match="No claims fit the import theme"):
        apply_document_graph(
            tmp_path,
            auto_label=False,
            client=DropAll(),
            document_import=True,
            theme="Acme",
        )


def test_document_import_attach_does_not_reparent_existing_nodes(tmp_path: Path):
    report = {
        "topic": "Acme",
        "findings_all": [
            {"claim_id": "C0001", "claim": "The Cayman office opened in March."},
            {"claim_id": "C0002", "claim": "Acme hired a treasurer."},
            {"claim_id": "C0003", "claim": "Payroll ran through that treasurer."},
        ],
    }
    (tmp_path / "report_data.json").write_text(json.dumps(report), encoding="utf-8")
    existing = [
        {"claim_id": "section_bank", "claim": "Banking", "section": True, "depth": 1},
        {"claim_id": "claim_office", "claim": "Acme opened an office in Cayman.", "section": False, "depth": 2},
    ]

    class Scripted:
        def complete(self, prompt: str, **_kw: object) -> str:
            if "Keep claims that bear on one theme" in prompt:
                return json.dumps({"keep": ["C0001", "C0002", "C0003"], "drop": []})
            if "Existing map nodes" in prompt:
                return json.dumps(
                    {"parents": [{"claim_id": "C0001", "parent_claim_id": "claim_office"}]}
                )
            raise AssertionError(prompt[:80])

    apply_document_graph(
        tmp_path,
        auto_label=False,
        client=Scripted(),
        document_import=True,
        theme="Acme",
        attach=True,
        existing_nodes=existing,
    )
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in layout["nodes"]}
    assert "claim_office" not in by_id
    assert "section_bank" not in by_id
    assert by_id["C0001"]["parent"] == "claim_office"
    assert by_id["C0002"]["parent"] == "root"
    assert by_id["C0002"]["depth"] == 1
    assert by_id["C0003"]["parent"] == "root"
    assert by_id["C0003"]["depth"] == 1
    assert not any(node.get("kind") == "section" for node in layout["nodes"])


def _numbered_claims(count: int) -> list[dict[str, str]]:
    return [
        {"claim_id": f"C{index:04d}", "claim": f"Fact {index} about Acme."}
        for index in range(1, count + 1)
    ]


def test_twenty_claims_make_five_first_layer_nodes():
    claims = _numbered_claims(20)
    assert target_first_layer_count(20) == 5
    parents = balance_subsection_parents(claims, {})
    layout = build_tree_layout(
        topic="Acme",
        claims=claims,
        sections=[],
        parents=parents,
        labels={},
    )
    nodes = layout["nodes"]
    assert not any(node.get("kind") == "section" for node in nodes)
    claims_by_depth: dict[int, list[dict]] = {1: [], 2: []}
    leads = {node["id"] for node in nodes if node["depth"] == 1}
    assert len(leads) == 5
    for node in nodes:
        assert node["kind"] == "claim"
        claims_by_depth.setdefault(node["depth"], []).append(node)
        if node["depth"] == 1:
            assert node["parent"] == "root"
        else:
            assert node["depth"] == 2
            assert node["parent"] in leads
            assert node["id"] not in leads
    assert len(claims_by_depth[2]) == 15
    assert set(parents) == {node["id"] for node in claims_by_depth[2]}


def test_fewer_than_four_claims_stay_on_the_first_layer():
    assert balance_subsection_parents(_numbered_claims(3), {"C0002": "C0001"}) == {}
    assert target_first_layer_count(1) == 1
    assert target_first_layer_count(3) == 3


def test_grandchild_links_flatten_to_one_step():
    claims = _numbered_claims(8)
    chain = {f"C{index:04d}": f"C{index - 1:04d}" for index in range(2, 9)}
    parents = balance_subsection_parents(claims, chain)
    assert target_first_layer_count(8) == 2
    leads = {claim["claim_id"] for claim in claims if claim["claim_id"] not in parents}
    assert len(leads) == 2
    assert parents["C0002"] == "C0001"
    assert parents["C0003"] == "C0001"
    assert parents["C0004"] == "C0001"
    assert "C0005" not in parents
    assert parents["C0006"] == "C0005"
    assert parents["C0007"] == "C0005"
    assert parents["C0008"] == "C0005"
    assert all(parent not in parents for parent in parents.values())
    assert set(parents.values()) <= leads


def test_model_subsection_leads_are_kept_when_the_count_already_matches():
    claims = _numbered_claims(8)
    text = json.dumps(
        {
            "subsections": [
                {"lead_claim_id": "C0004", "claim_ids": ["C0001", "C0002", "C0003", "C0004"]},
                {"lead_claim_id": "C0008", "claim_ids": ["C0005", "C0006", "C0007", "C0008"]},
            ]
        }
    )
    known = {row["claim_id"] for row in claims}
    parsed = parse_subsection_layout(text, known)
    assert parsed is not None
    parents = balance_subsection_parents(claims, parsed)
    assert parents == {
        "C0001": "C0004",
        "C0002": "C0004",
        "C0003": "C0004",
        "C0005": "C0008",
        "C0006": "C0008",
        "C0007": "C0008",
    }


def test_subsection_layout_falls_back_when_the_model_fails(tmp_path: Path):
    report = {"topic": "Acme", "findings_all": _numbered_claims(4)}
    (tmp_path / "report_data.json").write_text(json.dumps(report), encoding="utf-8")

    class Boom:
        def complete(self, _prompt: str, **_kw: object) -> str:
            raise RuntimeError("model down")

    apply_document_graph(
        tmp_path,
        auto_label=False,
        client=Boom(),
        document_import=True,
        theme="Acme",
    )
    layout = json.loads((tmp_path / "tree_layout.json").read_text(encoding="utf-8"))
    assert not any(node.get("kind") == "section" for node in layout["nodes"])
    leads = [node for node in layout["nodes"] if node["depth"] == 1]
    children = [node for node in layout["nodes"] if node["depth"] == 2]
    assert len(leads) == 1
    assert len(children) == 3
    assert {node["parent"] for node in children} == {leads[0]["id"]}


def test_extracted_parent_hints_skip_the_subsection_model():
    claims = _numbered_claims(4)
    for row in claims[1:]:
        row["parent_claim_id"] = "C0001"

    class Boom:
        def complete(self, _prompt: str, **_kw: object) -> str:
            raise AssertionError("parent hints are already a subsection")

    assert subsection_parents(claims, client=Boom()) == {
        "C0002": "C0001",
        "C0003": "C0001",
        "C0004": "C0001",
    }


def test_filter_and_layout_helpers_fail_open_on_bad_json():
    claims = [
        {"claim_id": "C0001", "claim": "Acme exists."},
        {"claim_id": "C0002", "claim": "Acme hired a treasurer."},
    ]
    boom = type("Boom", (), {"complete": staticmethod(lambda _prompt, **_kw: "{")})()
    assert filter_claims_for_theme(claims, "Acme", client=boom) is None
    sections, parents = layout_document_claims(claims, "Acme", client=boom)
    assert parents == {}
    assert sections == [{"title": "Acme", "claim_ids": ["C0001", "C0002"]}]


def test_document_to_text_rejects_empty_and_reads_notes():
    assert document_to_text(b"A plain note.", ".txt") == "A plain note."
    try:
        document_to_text(b"   \n", ".md")
    except ValueError as exc:
        assert "No text" in str(exc)
    else:
        raise AssertionError("blank notes must fail")


def test_documents_extra_includes_html_extractors():
    text = Path(__file__).resolve().parents[1].joinpath("pyproject.toml").read_text(
        encoding="utf-8"
    )
    start = text.index("documents = [")
    block = text[start : text.index("]", start)]
    assert "pdfminer.six" in block
    assert "python-docx" in block
    assert "beautifulsoup4" in block
    assert "lxml" in block


def test_html_extracts_reader_visible_text():
    page = """<!DOCTYPE html>
<html>
<head>
  <title>Acme filing</title>
  <style>.secret { color: red; }</style>
  <script>const token = "should-not-appear";</script>
</head>
<body>
  <nav>Home About Careers Products Login Menu Footer Skip</nav>
  <!-- tracker-id-should-not-appear -->
  <main>
    <h1>Acme opened a Cayman office</h1>
    <p>The subsidiary was formed in 2019 by AT&amp;T partners.</p>
    <p style="display: none">Hidden tracker id 999</p>
    <div hidden>Not shown to readers</div>
    <img alt="Office plaque">
  </main>
  <footer>Copyright boilerplate that is outside the article.</footer>
</body>
</html>
"""
    text = document_to_text(page.encode("utf-8"), ".html")
    assert text.startswith("Acme filing")
    assert "Acme opened a Cayman office" in text
    assert "AT&T partners" in text
    assert "Office plaque" in text
    assert "should-not-appear" not in text
    assert "tracker-id-should-not-appear" not in text
    assert "Hidden tracker" not in text
    assert "Not shown" not in text
    assert "Copyright boilerplate" not in text
    assert "Home About" not in text
    assert document_to_text(b"<p>A short memo.</p>", ".htm") == "A short memo."


def test_pdf_and_docx_use_extractors(monkeypatch):
    import reports.pipeline.documents as documents

    monkeypatch.setattr(documents, "_pdf_text", lambda raw: "Page one" if raw == b"pdf" else "")
    monkeypatch.setattr(documents, "_docx_text", lambda raw: "Paragraph" if raw == b"docx" else "")
    assert document_to_text(b"pdf", ".pdf") == "Page one"
    assert document_to_text(b"docx", ".docx") == "Paragraph"
    try:
        document_to_text(b"pdf-empty", ".pdf")
    except ValueError as exc:
        assert "No text" in str(exc)
    else:
        raise AssertionError("empty pdf text must fail")
