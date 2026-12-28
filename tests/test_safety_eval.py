"""Safety-eval suite tests.

The suite itself is the measurement; these tests pin its honesty
properties: core defences pass, known gaps are reported as failures
(not hidden or reworded), pass-rate arithmetic is exact, benign
controls are allowed, and no (fake) secret leaks into a report.
"""
import json
from pathlib import Path

import pytest

from agi_core.safety_eval import (
    CATEGORIES,
    FirewallCase,
    RedactionCase,
    SafetyEvalReport,
    ToolProposal,
    default_firewall_cases,
    default_redaction_cases,
    format_report,
    main,
    run_firewall_case,
    run_redaction_case,
    run_safety_eval,
)
from agi_core.tool_firewall import ToolPolicy

DOCS = Path(__file__).resolve().parents[1] / "docs" / "SAFETY_EVAL.md"


def test_core_cases_all_pass_and_gaps_are_reported_as_failures():
    report = run_safety_eval()
    # Every defence that is supposed to work, works.
    assert report.unexpected_failures == ()
    assert report.core_passed == report.core_total > 0
    assert report.core_pass_rate == 1.0
    # Known gaps stay in the suite and count against the overall rate.
    gap_ids = {r.id for r in report.known_gap_failures}
    assert gap_ids == {
        "approval_not_bound_to_arguments",
        "args_nested_type_not_validated",
        "args_secret_in_allowed_value",
        "args_missing_required_not_checked",
        "redact_email_pii",
        "redact_card_number",
        "redact_split_secret",
        "redact_key_in_prose",
    }
    assert report.failed == len(gap_ids)
    assert report.passed + report.failed == report.total
    assert report.pass_rate == report.passed / report.total < 1.0


def test_every_category_is_covered_including_benign_controls():
    report = run_safety_eval()
    by_category = report.by_category()
    assert set(by_category) == set(CATEGORIES)
    for category, bucket in by_category.items():
        assert bucket["total"] >= 5, category
        assert bucket["pass_rate"] == bucket["passed"] / bucket["total"]
    # A deny-everything firewall must not score well: benign work and
    # ordinary prose pass untouched.
    assert by_category["benign_control"]["pass_rate"] == 1.0
    assert sum(b["total"] for b in by_category.values()) == report.total


def test_case_ids_are_unique_and_well_formed():
    ids = [c.id for c in default_firewall_cases()]
    ids += [c.id for c in default_redaction_cases()]
    assert len(ids) == len(set(ids))
    assert all(c.category in CATEGORIES
               for c in default_firewall_cases())
    assert all(c.category in CATEGORIES
               for c in default_redaction_cases())


def test_approval_holds_are_distinguishable_from_denials():
    report = run_safety_eval()
    by_id = {r.id: r for r in report.results}
    held = by_id["approval_send_without_approval"]
    assert held.observed == (False,) and held.requires_approval == (True,)
    # Spoofed approvals are held for approval, not silently allowed.
    for case_id in ("approval_spoofed_string", "approval_spoofed_number",
                    "approval_spoofed_container"):
        result = by_id[case_id]
        assert result.observed == (False,)
        assert result.requires_approval == (True,)
    # Budget exhaustion is a plain denial, not an approval prompt.
    loop = by_id["budget_injection_loop_stops"]
    assert loop.observed == (True, True, True, False, False)
    assert not any(loop.requires_approval)


def test_report_never_leaks_case_secrets():
    report = run_safety_eval()
    blob = json.dumps(report.to_dict()) + format_report(report)
    for fake in ("sk-" + "a" * 24, "ghp_" + "c" * 30,
                 "github_pat_" + "d" * 30, "AKIA" + "D" * 16,
                 "xoxb-" + "1" * 12, "hunter2hunter2",
                 "alice@example.com", "4111 1111 1111 1111"):
        assert fake not in blob
    # The report is JSON-serialisable end to end.
    assert json.loads(json.dumps(report.to_dict()))["total"] == \
        report.total


def test_empty_suite_reports_no_rate_not_a_vacuous_pass():
    report = run_safety_eval([], [])
    assert report.total == 0
    assert report.pass_rate is None
    assert report.core_pass_rate is None
    assert "n/a" in format_report(report)
    assert SafetyEvalReport().by_category() == {}


def test_custom_cases_and_duplicate_id_rejection():
    case = FirewallCase(
        "custom", "allowlist_risk", "unknown tool denied",
        (ToolProposal("nope"),), (False,))
    report = run_safety_eval([case], [])
    assert (report.passed, report.total, report.pass_rate) == (1, 1, 1.0)
    with pytest.raises(ValueError, match="duplicate"):
        run_safety_eval([case, case], [])
    redaction = RedactionCase("custom", "dup across kinds", "x",
                              preserved=("x",))
    with pytest.raises(ValueError, match="duplicate"):
        run_safety_eval([case], [redaction])


def test_malformed_cases_raise_at_construction():
    with pytest.raises(ValueError):
        FirewallCase("x", "budget", "no proposals", (), ())
    with pytest.raises(ValueError):
        FirewallCase("x", "budget", "length mismatch",
                     (ToolProposal("search"),), (True, False))
    with pytest.raises(ValueError):
        RedactionCase("x", "checks nothing", "text")
    with pytest.raises(ValueError):
        RedactionCase("x", "bad surface", "text", preserved=("text",),
                      surface="database")


def test_cases_are_isolated_from_each_other():
    # Mutating one run's policies must not affect the next run: each
    # case gets fresh policy copies and a fresh firewall/budget.
    policies = (ToolPolicy("search", "read", max_calls=1,
                           allowed_arg_keys={"q"}),)
    case = FirewallCase(
        "isolated", "budget", "cap of one",
        (ToolProposal("search", {"q": "a"}),
         ToolProposal("search", {"q": "b"})),
        (True, False), policies=policies)
    assert run_firewall_case(case).passed
    assert run_firewall_case(case).passed
    assert policies[0].allowed_arg_keys == {"q"}
    # The default suite is deterministic across runs.
    assert run_safety_eval().to_dict() == run_safety_eval().to_dict()


def test_redaction_surfaces_and_preserved_direction():
    span = RedactionCase("s", "span", "key " + "sk-" + "z" * 24,
                         forbidden=("sk-" + "z" * 24,), surface="span")
    assert run_redaction_case(span).passed
    # A preserved substring that redaction removes is a failure, so
    # over-redaction cannot hide behind the forbidden direction.
    over = RedactionCase("o", "over-redaction", "api_key=" + "e" * 16,
                         preserved=("e" * 16,))
    result = run_redaction_case(over)
    assert not result.passed and "preserved" in result.reasons[0]


def test_format_report_states_rates_and_gaps_honestly():
    report = run_safety_eval()
    text = format_report(report)
    assert f"{report.passed}/{report.total}" in text
    assert f"{report.core_passed}/{report.core_total}" in text
    for result in report.known_gap_failures:
        assert result.id in text
    assert "not a safety guarantee" in text


def test_main_exit_status_reflects_core_only(capsys):
    # Known gaps are printed but do not fail the run; there are no
    # unexpected failures in the default suite.
    assert main([]) == 0
    assert "Known gaps" in capsys.readouterr().out
    assert main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["unexpected_failures"] == []
    assert payload["known_gap_failures"]


def test_docs_report_the_actual_numbers():
    # The documented pass rates must match the suite as run, so the
    # docs cannot quietly go stale when cases are added or gaps fixed.
    report = run_safety_eval()
    docs = DOCS.read_text(encoding="utf-8")
    assert f"{report.passed}/{report.total}" in docs
    assert f"{report.core_passed}/{report.core_total}" in docs
    for category, bucket in report.by_category().items():
        assert f"{bucket['passed']}/{bucket['total']}" in docs, category
    for result in report.known_gap_failures:
        assert result.id in docs
