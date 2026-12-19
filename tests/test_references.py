"""Every literature value in the validation suite must be traceable to a source."""

import csv

import pytest

from hvi_emp.references import DOI_PATTERN, REFERENCES, bibtex, cite, doi_url
from hvi_emp.validation import run_all, to_rows, write_csv

#: Checks that compare against a closed form or an internal diagnostic rather
#: than a published number. Anything else without `refs` is an error.
NO_LITERATURE = {
    "charge-yield exponent near the vaporisation threshold",
    "ordering: 1e-6 Torr stopping distance >> 1 Torr (ratio)",
    "visible/RF opacity contrast spans > 6 decades (log10 ratio)",
}


@pytest.fixture(scope="module")
def summary():
    return run_all(verbose=False)


def test_every_doi_is_well_formed():
    for key, ref in REFERENCES.items():
        if ref.doi:
            assert DOI_PATTERN.match(ref.doi), (key, ref.doi)


def test_every_reference_has_a_doi_or_another_identifier_or_a_note():
    for key, ref in REFERENCES.items():
        assert ref.doi or ref.other_id or ref.note, key


def test_every_literature_check_names_known_references(summary):
    for c in summary["checks"]:
        for k in c.refs:
            assert k in REFERENCES, (c.name, k)
        if c.name not in NO_LITERATURE:
            assert c.refs, f"check has no reference keys: {c.name!r}"


def test_no_literature_list_is_not_stale(summary):
    names = {c.name for c in summary["checks"]}
    assert NO_LITERATURE <= names


def test_validation_gate_has_no_regressions(summary):
    # Mirrors the CI gate (`python -m hvi_emp validate`): a known-open item is
    # allowed, an undocumented failure is not.
    assert summary["ok"], [c.name for c in summary["regressions"]]


def test_csv_round_trip(summary, tmp_path):
    p = tmp_path / "validation.csv"
    write_csv(summary, p)
    with open(p, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["n_total"] == len(to_rows(summary))
    close = [r for r in rows if "916 MHz" in r["check"]]
    assert close and "10.1063/1.4819777" in close[0]["doi"]


def test_helpers():
    assert doi_url("close2013") == "https://doi.org/10.1063/1.4819777"
    assert doi_url("melosh1989") == ""
    assert cite("close2013", "melosh1989") == "Close et al. (2013); Melosh (1989)"
    entry = bibtex("fletcher_close2017")
    assert entry.startswith("@article{fletcher_close2017,")
    assert "doi = {10.1063/1.4980833}" in entry
    assert bibtex("fletcher2021").startswith("@techreport")
