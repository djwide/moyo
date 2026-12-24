from pathlib import Path

import pytest

from pipeline.citations import (
    citation_entry,
    citation_match_keys,
    extract_citations,
    extract_inline_links,
    extract_reference_map,
    resolve_claim_citations,
)
from pipeline.sources import build_source_registry


def test_numeric_llm_citation_resolves_to_reference_text():
    answer = """
The filing confirms the acquisition.[18]

## Sources
18. Example filing — https://example.com/filing
"""
    refs = extract_reference_map(answer)

    citations = resolve_claim_citations(
        claim="The filing confirms the acquisition.",
        excerpt="The filing confirms the acquisition.[18]",
        llm_citations=["18"],
        chunk_citations=["Example filing — https://example.com/filing"],
        reference_map=refs,
    )

    assert citations == ["Example filing — https://example.com/filing"]


def test_unresolved_reference_number_never_becomes_a_source():
    assert citation_entry("[18]")["label"] == ""
    assert citation_entry("[18] https://example.com/filing") == {
        "label": "example.com",
        "url": "https://example.com/filing",
        "text": "[18] https://example.com/filing",
    }

    sources, findings = build_source_registry(
        [
            {
                "claim_id": "C1",
                "citations": ["18", "Example filing — https://example.com/filing"],
            }
        ]
    )

    assert [source["label"] for source in sources] == ["Example filing"]
    assert findings[0]["source_refs"] == ["S1"]


def test_chunk_bibliography_is_not_inherited():
    citations = resolve_claim_citations(
        claim="In August 2021, Politico reported a harassment allegation.",
        excerpt="In August 2021, Politico published a report detailing allegations.",
        llm_citations=[
            '"Former aide accuses Texas Rep. Vicente Gonzalez of sexual harassment," Aug. 2021'
        ],
        chunk_citations=[
            "House.gov official biography",
            "Biographical Directory of the United States Congress",
            "https://clerk.house.gov/",
        ],
    )
    assert citations == []


def test_stored_url_absent_from_excerpt_is_dropped():
    citations = resolve_claim_citations(
        claim="He was criticized for a comment about his rival.",
        excerpt="In 2022 he was criticized for a comment about his rival Mayra Flores.",
        llm_citations=["https://www.fec.gov/data/candidate/H6TX15112/"],
        chunk_citations=["https://disclosures-clerk.house.gov/"],
    )
    assert citations == []


def test_footer_url_matches_excerpt_by_name():
    citations = resolve_claim_citations(
        claim="OpenSecrets lists his top donors.",
        excerpt="OpenSecrets lists his top donors for the 2024 cycle.",
        chunk_citations=[
            "https://www.opensecrets.org/members-of-congress/vicente-gonzalez/summary",
            "https://clerk.house.gov/",
            "https://www.fec.gov/data/candidate/H6TX15112/",
        ],
    )
    assert citations == [
        "https://www.opensecrets.org/members-of-congress/vicente-gonzalez/summary"
    ]


def test_named_outlet_without_matching_url_stays_unverified():
    citations = resolve_claim_citations(
        claim="Politico reported a harassment allegation.",
        excerpt="In August 2021, Politico published a report detailing allegations.",
        chunk_citations=[
            "https://clerk.house.gov/",
            "https://www.fec.gov/data/candidate/H6TX15112/",
        ],
    )
    assert citations == []


def test_numbered_marker_still_resolves_when_excerpt_contains_it():
    citations = resolve_claim_citations(
        claim="The disclosure lists outside income.",
        excerpt="The disclosure lists outside income.[3]",
        llm_citations=[],
        chunk_citations=[
            "https://clerk.house.gov/",
            "https://www.opensecrets.org/members-of-congress/summary",
        ],
        reference_map={
            "3": "House Clerk — https://disclosures-clerk.house.gov/public_disc/financial-pdfs/2024/10056131.pdf"
        },
    )
    assert citations == [
        "House Clerk — https://disclosures-clerk.house.gov/public_disc/financial-pdfs/2024/10056131.pdf"
    ]


_HAMILTON_URL = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/ABC"
_HELLES_URL = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/OTHER"
_INLINE_CHUNK = """#### 11. Initial Parity of Opposing Forces
* **Claim:** Sir Ian Hamilton launched the expedition with five divisions against a roughly equivalent Ottoman force, violating standard military doctrine. [Established Record] [NZ History](%s)
* **Passage/Citation:** *NZ History (Evacuation)*: "Essentially, the Allies did not have enough men."

#### 14. 9th Ottoman Division
* **Claim:** Colonel Halil Sami Bey's 9th Division held Southern Helles beaches against the British landing. [Established Record] [1914-1918 Online](%s)
""" % (
    _HAMILTON_URL,
    _HELLES_URL,
)


def test_inline_markdown_link_survives_rewritten_excerpt():
    links = extract_inline_links(_INLINE_CHUNK)
    citations = resolve_claim_citations(
        claim=(
            "Sir Ian Hamilton launched the Gallipoli expedition with five divisions "
            "against a roughly equivalent Ottoman force."
        ),
        excerpt=(
            "Sir Ian Hamilton launched the Gallipoli expedition with five divisions "
            "against a roughly equivalent Ottoman force."
        ),
        llm_citations=["NZ History"],
        inline_links=links,
    )
    assert citations == [f"NZ History — {_HAMILTON_URL}"]


def test_inline_markdown_link_stays_on_its_own_line():
    links = extract_inline_links(_INLINE_CHUNK)
    citations = resolve_claim_citations(
        claim=(
            "Colonel Halil Sami Bey's 9th Division held the beaches at Southern "
            "Helles against the British landing."
        ),
        excerpt=(
            "Colonel Halil Sami Bey's 9th Division held the beaches at Southern "
            "Helles against the British landing."
        ),
        inline_links=links,
    )
    assert citations == [f"1914-1918 Online — {_HELLES_URL}"]


def test_grounding_redirect_does_not_match_by_host():
    citations = resolve_claim_citations(
        claim="Google published a note about the campaign.",
        excerpt="Google published a note about the campaign.",
        chunk_citations=[f"NZ History — {_HAMILTON_URL}"],
    )
    assert citations == []


def test_turkish_kaynaklar_heading_is_a_citation_section():
    text = """
Oy çokluğuyla kabul edildi.

Kaynaklar:
- Hürriyet — https://www.hurriyet.com.tr/gundem/vote
"""
    citations = extract_citations(text)
    assert citations[0] == "Hürriyet — https://www.hurriyet.com.tr/gundem/vote"


def test_accented_outlet_matches_ascii_host():
    assert "hurriyet" in citation_match_keys("https://www.hurriyet.com.tr/gundem/vote")
    citations = resolve_claim_citations(
        claim="Hürriyet reported that the vote passed.",
        excerpt="Hürriyet reported that the vote passed.",
        chunk_citations=["https://www.hurriyet.com.tr/gundem/vote"],
    )
    assert citations == ["https://www.hurriyet.com.tr/gundem/vote"]


def test_translated_claim_keeps_link_on_the_turkish_source_line():
    chunk = "Hamilton beş tümenle seferi başlattı. [Hürriyet](https://www.hurriyet.com.tr/gundem/vote)\n"
    links = extract_inline_links(chunk)
    citations = resolve_claim_citations(
        claim="Hurriyet reported that Hamilton launched the expedition with five divisions.",
        excerpt="Hurriyet reported that Hamilton launched the expedition with five divisions.",
        inline_links=links,
    )
    assert citations == ["Hürriyet — https://www.hurriyet.com.tr/gundem/vote"]


def test_foreign_line_span_keeps_its_link_without_shared_words():
    chunk = "Beş tümenle sefer başladı. [AA](https://www.aa.com.tr/tr/gundem/vote)\n"
    links = extract_inline_links(chunk)
    citations = resolve_claim_citations(
        claim="The expedition began with five divisions.",
        excerpt="The expedition began with five divisions.",
        inline_links=links,
        chunk_start_line=10,
        raw_start_line=10,
        raw_end_line=10,
    )
    assert citations == ["AA — https://www.aa.com.tr/tr/gundem/vote"]


def test_excerpt_url_is_kept():
    citations = resolve_claim_citations(
        claim="The filing is public.",
        excerpt="See the filing at https://disclosures-clerk.house.gov/.",
        llm_citations=["Politico"],
        chunk_citations=["https://www.fec.gov/"],
    )
    assert citations == ["https://disclosures-clerk.house.gov/"]


def test_onepage_links_only_to_the_live_map_and_cited_sources():
    from build_report import check_onepage_links

    content = {
        "live": {"href": "https://moyomap.com/maps/m1"},
        "onepage": {"priority": [{"live": {"href": "https://moyomap.com/maps/m1?claim=C0004"},
                                  "source": {"url": "https://example.com/a?x=1&y=2"}}]},
    }
    check_onepage_links(
        '<a class="snap-live" href="https://moyomap.com/maps/m1">x</a>'
        '<a href="https://moyomap.com/maps/m1?claim=C0004">x</a><a href="https://example.com/a?x=1&amp;y=2">x</a>',
        content,
    )
    with pytest.raises(SystemExit):
        check_onepage_links('<a href="https://elsewhere.example/">x</a>', content)


def test_title_surfaces_use_only_report_date():
    """Cover / one-pager / exec stamp must not also print generated_at."""
    root = Path(__file__).resolve().parents[1] / "reports" / "design-system"
    dated = [
        root / "templates" / "onepage.html.j2",
        root / "pages" / "cover.j2",
    ]
    undated = [root / "pages" / "executive_summary.j2"]
    for path in dated + undated:
        text = path.read_text(encoding="utf-8")
        assert "generated_at" not in text, path.name
        assert "format_timestamp" not in text, path.name
        if path in dated:
            assert "report_date" in text, path.name
