"""Honesty and structure guards for README.md.

The README is the project's public claim surface, so it is tested like
code: key sections and links must exist and resolve, the honest
framing ("research scaffold, not a claim of achieved AGI") must stay,
the evidence table must keep its limits column, and hype phrases that
would overclaim capability must not creep in.  Deliberately
dependency-free; reads only files in this repo.
"""
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_README = (_ROOT / "README.md").read_text(encoding="utf-8")
_LOWER = _README.lower()

KEY_SECTIONS = (
    "## Start here",
    "## Architecture",
    "## Quick start",
    "## Evidence",
    "## Modules (`src/agi_core/`)",
    "## Evaluation philosophy",
    "## AGI Blueprint",
    "## FAQ",
    "## Contributing",
    "## License",
)

KEY_LINKS = (
    "docs/RESEARCH.md",
    "docs/INDEX.md",
    "docs/MODULES.md",
    "docs/TUTORIAL.md",
    "docs/LLM_INTEGRATION.md",
    "docs/SAFETY_EVAL.md",
    "docs/ROADMAP.md",
    "benchmarks/README.md",
    "benchmarks/results.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    "LICENSE",
)

FAQ_QUESTIONS = (
    "### Is this AGI?",
    "### Does it outperform large language models?",
    "### Do I need an API key or internet access?",
    '### Why is there no single "AGI score"?',
    "### Is it ready for production use?",
    "### How do I add a module or a benchmark?",
    "### How do I cite this?",
)

# Hype that must never appear, even negated: if a future edit needs to
# discuss one of these, it should do so in docs/RESEARCH.md with
# citations, not as README marketing copy.
BANNED_PHRASES = (
    "state-of-the-art",
    "state of the art",
    "sentient",
    "superintelligen",
    "human-level intelligence",
    "human level intelligence",
    "beats gpt",
    "outperforms gpt",
    "better than gpt",
    "production-ready",
    "production ready",
    "world's first",
    "worlds first",
    "revolutionary",
    "guaranteed safe",
    "fully autonomous agi",
    "consciousness achieved",
)


def test_key_sections_present_in_order():
    positions = []
    for section in KEY_SECTIONS:
        assert section in _README, f"missing README section: {section}"
        positions.append(_README.index(section))
    assert positions == sorted(positions), "README sections out of order"


def test_honest_framing_present():
    assert "research scaffold, not a claim of" in _LOWER
    assert "achieved agi" in _LOWER  # only in the negated framing, below
    assert "no aggregate" in _LOWER and '"agi score"' in _LOWER
    assert "toy" in _LOWER and "small n" in _LOWER
    assert "alpha research code" in _LOWER
    # The FAQ must answer its own headline question plainly.
    faq = _README.split("### Is this AGI?", 1)[1]
    assert faq.lstrip().startswith("No."), "FAQ must answer 'Is this AGI?' with No"


def test_no_fake_claims():
    for phrase in BANNED_PHRASES:
        assert phrase not in _LOWER, f"banned hype phrase in README: {phrase!r}"
    # "achieved AGI" may only appear negated ("not a claim of ...").
    for match in re.finditer(r"achieved agi", _LOWER):
        window = _LOWER[max(0, match.start() - 40):match.start()]
        assert "not" in window, f"unnegated 'achieved AGI' claim: ...{window!r}"
    # An "AGI score" may only be mentioned to say there isn't one.
    for match in re.finditer(r'"agi score"', _LOWER):
        window = _LOWER[max(0, match.start() - 40):match.start()]
        assert "no " in window, f"'AGI score' mentioned without negation: ...{window!r}"
    assert not re.search(r"\b(is|are|has|have) (an? )?agi\b", _LOWER)
    assert not re.search(r"\b(is|are) (sentient|conscious)\b", _LOWER)


def test_badges_free():
    assert "shields.io" not in _LOWER
    assert "badge" not in _LOWER
    assert "![" not in _README, "no image embeds (badges) in README"


def test_evidence_table_has_limits_column_and_rows():
    section = _README.split("## Evidence", 1)[1].split("\n## ", 1)[0]
    assert "| Claim | Evidence in this repo | Reproduce it |" in section
    assert "What it does **not** show" in section
    rows = [
        line for line in section.splitlines()
        if line.startswith("|") and "---" not in line
    ]
    # Header plus at least five claim rows.
    assert len(rows) >= 6, f"evidence table too thin: {len(rows)} rows"
    for row in rows[1:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 4 and all(cells), f"evidence row missing a cell: {row}"


def test_key_links_present_and_all_relative_links_resolve():
    targets = re.findall(r"\]\(([^)]+)\)", _README)
    for link in KEY_LINKS:
        assert link in targets, f"missing key README link: {link}"
    headings = {
        re.sub(r"[^a-z0-9 ]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#+\s+(.+)$", _README, re.M)
    }
    for target in targets:
        if target.startswith("#"):
            assert target[1:] in headings, f"broken README anchor: {target}"
        elif "://" not in target:
            assert (_ROOT / target).exists(), f"broken README link: {target}"


def test_faq_questions_present():
    for question in FAQ_QUESTIONS:
        assert question in _README, f"missing FAQ question: {question}"


def test_quick_start_commands_present():
    for command in (
        "python -m pip install -e .",
        "agi-core demo",
        "agi-core eval",
        "agi-core modules",
        "python examples/gridworld_learner.py",
        "python benchmarks/run_benchmarks.py",
        "python -m pytest",
    ):
        assert command in _README, f"missing quick-start command: {command}"


def test_python_version_claim_matches_pyproject():
    pyproject = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*">=([0-9]+\.[0-9]+)"', pyproject)
    assert match, "requires-python not found in pyproject.toml"
    assert f"Python {match.group(1)}+" in _README


def test_modules_named_in_readme_exist():
    section = _README.split("## Modules", 1)[1].split("\n## ", 1)[0]
    named = set(re.findall(r"`([a-z_]+)`", section)) - {"src"}
    existing = {p.stem for p in (_ROOT / "src" / "agi_core").glob("*.py")}
    missing = sorted(named - existing)
    assert not missing, f"README names modules that do not exist: {missing}"
