"""Streamlit AppTest checks for every dashboard page (uses the committed data/processed outputs)."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
PAGES = sorted((APP / "pages").glob("*.py"))
SUMMARY = json.loads((APP.parent / "data" / "processed" / "summary.json").read_text())


def _run(path) -> AppTest:
    return AppTest.from_file(str(path), default_timeout=90).run()


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_page_renders(path):
    at = _run(path)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title


def test_entrypoint():
    assert not AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=90).run().exception


def test_overview_counts_match_summary():
    at = _run(APP / "pages" / "1_overview.py")
    o = SUMMARY["policy"]["test"]
    approved = next(m for m in at.metric if m.label == "Frauds approved")
    assert approved.value == f"{o['fraud_approved']:,}"
    flagged = next(m for m in at.metric if m.label == "Frauds flagged")
    assert flagged.value == f"{o['fraud_flagged']:,} of {o['frauds']:,}"


def test_scoring_filters_and_unknown_id():
    at = _run(APP / "pages" / "4_scoring.py")
    at.text_input[0].input("999999999").run()
    assert any("No test-period transaction" in w.value for w in at.warning)
    at.text_input[0].input("abc").run()
    assert any("whole numbers" in w.value for w in at.warning)
    assert not at.exception


def test_simulator_rejects_inverted_thresholds_and_reacts_to_costs():
    at = _run(APP / "pages" / "5_simulator.py")
    total = next(m for m in at.metric if m.label == "Total vs approving everything").value
    at.number_input(key="t_review").set_value(0.9).run()
    at.number_input(key="t_reject").set_value(0.5).run()
    assert any("must be at or below" in e.value for e in at.error)
    at.number_input(key="t_reject").set_value(1.0).run()
    at.number_input[2].set_value(50.0).run()      # cost per manual review
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Total vs approving everything").value != total


def test_transactions_filters():
    at = _run(APP / "pages" / "2_transactions.py")
    at.multiselect[0].set_value([]).run()
    assert any("No transactions match" in i.value for i in at.info)


def _metric(at, label):
    return next(m for m in at.metric if m.label == label)


@pytest.mark.parametrize("t_reject", [0.0, 1e-6, 0.002])
def test_simulator_low_rejection_threshold_does_not_crash(t_reject):
    """Rejection threshold at zero or below the smallest point of the chart grid: no exception, charts replaced by a note."""
    at = _run(APP / "pages" / "5_simulator.py")
    at.number_input(key="t_review").set_value(0.0).run()
    at.number_input(key="t_reject").set_value(t_reject).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error
    assert any("no review band left" in i.value for i in at.info)


def test_simulator_zero_review_threshold_keeps_charts():
    at = _run(APP / "pages" / "5_simulator.py")
    at.number_input(key="t_review").set_value(0.0).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not any("no review band left" in i.value for i in at.info)


def test_simulator_reviewer_catch_rate_splits_prevented_and_missed():
    at = _run(APP / "pages" / "5_simulator.py")
    o = SUMMARY["policy"]["test"]
    at.slider[1].set_value(50).run()               # reviewers catch 50% of reviewed frauds
    assert not at.exception
    flagged = _metric(at, "Frauds flagged").value  # historical: unchanged by the assumption
    assert flagged == f"{o['fraud_flagged']:,} of {o['frauds']:,}"
    prevented = float(_metric(at, "Expected frauds prevented").value.split(" of ")[0])
    missed = float(_metric(at, "Expected frauds missed").value)
    assert prevented == pytest.approx(o["fraud_rejected"] + 0.5 * o["fraud_reviewed"])
    assert missed == pytest.approx(o["fraud_approved"] + 0.5 * o["fraud_reviewed"])
    assert prevented + missed == pytest.approx(o["frauds"])
