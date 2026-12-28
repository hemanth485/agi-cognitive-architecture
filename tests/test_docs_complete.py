"""Documentation completeness and honesty guards.

Every ``docs/*.md`` file must be discoverable from ``docs/INDEX.md``
(linked by its plain relative filename), the FAQ/glossary pair must
stay linked and internally consistent, relative links in those entry
documents must resolve, and no document may claim achieved AGI: the
phrase may only appear negated ("not achieved AGI", "not a claim of
achieved AGI"), as may direct equivalents ("this is AGI", "AGI has
been achieved", a quoted "AGI score" presented as a real metric).
Deliberately dependency-free; reads only files in this repo.
"""
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_DOCS = _ROOT / "docs"
_INDEX = (_DOCS / "INDEX.md").read_text(encoding="utf-8")

# Claim-shaped phrases. Each match is allowed only when negated in the
# same sentence/clause before it (see _is_negated).
_CLAIM_PATTERNS = (
    r"achieved agi",
    r"agi (?:has been |is |was )?achieved",
    r"\b(?:achieved|reached|attained) (?:agi|artificial general intelligence)\b",
    r"\b(?:is|are|was|were|has|have|had) (?:an? |the )?agi\b",
    r"[\"“]agi score[\"”]",
    r"human-level intelligence",
    r"superintelligen",
    r"\bis (?:sentient|conscious)\b",
    r"consciousness achieved",
)

_NEGATION = re.compile(r"\b(?:not|no|never|without)\b|n't\b|instead of\b")


def _is_negated(lower_text, start):
    """True if a negation precedes ``start`` in the same sentence."""
    window = lower_text[max(0, start - 100):start]
    # Do not let a negation from a previous sentence excuse a claim.
    window = re.split(r"[.!?]\s", window)[-1]
    return bool(_NEGATION.search(window))


def _doc_files():
    return sorted(_DOCS.glob("*.md"))


def _links(text):
    return [t.split("#", 1)[0] for t in re.findall(r"\]\(([^)]+)\)", text)]


def test_every_doc_is_linked_from_index():
    targets = _links(_INDEX)
    missing = [p.name for p in _doc_files() if p.name not in targets]
    assert not missing, (
        f"docs not linked from docs/INDEX.md: {missing} "
        "(add a row for each new document)"
    )


def test_index_relative_links_resolve():
    for target in _links(_INDEX):
        if target and "://" not in target:
            assert (_DOCS / target).exists(), f"broken INDEX link: {target}"


def test_faq_and_glossary_exist_and_are_linked():
    for name in ("FAQ.md", "GLOSSARY.md"):
        assert (_DOCS / name).is_file(), f"missing docs/{name}"
        assert name in _links(_INDEX), f"docs/{name} not linked from INDEX.md"
    faq = (_DOCS / "FAQ.md").read_text(encoding="utf-8")
    glossary = (_DOCS / "GLOSSARY.md").read_text(encoding="utf-8")
    # The pair cross-links, and the FAQ answers its headline plainly.
    assert "GLOSSARY.md" in _links(faq)
    assert "FAQ.md" in _links(glossary)
    answer = faq.split("### Is this AGI?", 1)[1]
    assert answer.lstrip().startswith("No."), "FAQ must answer 'Is this AGI?' with No"


def test_faq_glossary_relative_links_resolve():
    for name in ("FAQ.md", "GLOSSARY.md"):
        text = (_DOCS / name).read_text(encoding="utf-8")
        for target in _links(text):
            if target and "://" not in target:
                assert (_DOCS / target).exists(), f"broken link in {name}: {target}"


def test_glossary_terms_alphabetical_and_defined():
    glossary = (_DOCS / "GLOSSARY.md").read_text(encoding="utf-8")
    rows = [
        line for line in glossary.splitlines()
        if line.startswith("| **") and "---" not in line
    ]
    assert len(rows) >= 20, f"glossary too thin: {len(rows)} terms"
    terms = []
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 3 and all(cells), f"glossary row incomplete: {row}"
        terms.append(re.sub(r"[*()]", "", cells[0]).strip().lower())
    assert terms == sorted(terms), "glossary terms out of alphabetical order"
    for required in ("agi", "cognitive cycle", "global workspace",
                     "impasse", "research scaffold", "world model"):
        assert required in terms, f"glossary missing term: {required}"


def test_no_agi_achieved_claims_in_docs():
    for path in _doc_files():
        # Collapse line wraps / blockquote markers so a claim split
        # across lines ("achieved\n> AGI") cannot evade the patterns.
        lower = re.sub(
            r"\s+", " ", path.read_text(encoding="utf-8").lower().replace(">", " ")
        )
        for pattern in _CLAIM_PATTERNS:
            for match in re.finditer(pattern, lower):
                assert _is_negated(lower, match.start()), (
                    f"unnegated AGI claim in docs/{path.name}: "
                    f"...{lower[max(0, match.start() - 60):match.end()]!r} "
                    f"(pattern {pattern!r})"
                )
