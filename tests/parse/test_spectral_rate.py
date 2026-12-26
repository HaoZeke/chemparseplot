"""The rate report of spectral-instanton is read into typed rows."""

import copy
import json
import math
from pathlib import Path

import pytest

from chemparseplot.parse.spectral_rate import (
    BAR_PARTS,
    REPORT_SCHEMA,
    merge_rate_reports,
    read_rate_report,
)

REPORT = Path(__file__).parents[1] / "fixtures/spectral_instanton/eckart-report.json"

#: Rate constants of H + CH4 at 300 K as the quickstart of the program prints them.
CONSTANTS = {
    "unit": "cm3/s",
    "harmonic_tst": {
        "value": 1.8985e-20,
        "ln_value": math.log(1.8985e-20),
        "bar": None,
        "lower": None,
        "upper": None,
        "numerical_bar": 7.9e-9,
    },
    "recommended": {
        "value": 9.8947e-20,
        "ln_value": math.log(9.8947e-20),
        "bar": 0.38,
        "lower": 6.75e-20,
        "upper": 1.45e-19,
        "numerical_bar": 5.2e-5,
    },
    "plain_instanton": {
        "value": 1.8439e-19,
        "ln_value": math.log(1.8439e-19),
        "bar": 1.0,
        "lower": 6.75e-20,
        "upper": 5.04e-19,
        "numerical_bar": 5.2e-5,
    },
}


@pytest.fixture
def document():
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_the_report_of_the_quickstart_is_read():
    report = read_rate_report(REPORT)
    assert report.command == "rate"
    assert report.system == "symmetric Eckart toy"
    assert report.pes == "eckart"
    assert report.strictness == "certified"
    assert report.crate_version == "0.16.0"
    assert report.crossover.to("kelvin").magnitude == 300.0
    row, colder = report.rows
    assert report.rated() == (row, colder)
    assert row.temperature.to("kelvin").magnitude == 150.0
    assert colder.temperature.to("kelvin").magnitude == 100.0
    assert row.status == "ok"
    assert row.formula == "gaussian"
    assert row.ln_kappa == 8.161391858098671
    assert row.bar == 8.018946192597123e-8
    assert row.bar_parts["orbit"] == 5e-8
    assert set(row.bar_parts) <= set(BAR_PARTS)
    assert "interpolation" not in row.bar_parts
    assert (row.forces, row.hvps) == (1393, 3869)
    assert row.hvp_parts == {"saddle": 1, "orbit": 3249, "determinant": 619}
    assert sum(row.hvp_parts.values()) == row.hvps
    assert row.wall.to("second").magnitude == 0.014531945
    assert row.recommended.formula == "plain"
    assert row.recommended.ln_kappa == row.ln_kappa
    assert row.rate_constant is None
    assert row.refusal is None
    assert row.raw["orbit"]["cosines"] == 48


def test_a_mapping_reads_like_its_file(document):
    assert read_rate_report(document).rows[0].ln_kappa == 8.161391858098671


def test_rate_constants_keep_their_unit_and_their_bars(document):
    document["results"][0]["rate_constant"] = copy.deepcopy(CONSTANTS)
    constants = read_rate_report(document).rows[0].rate_constant
    plain = constants.plain_instanton
    assert constants.unit == plain.unit == "cm3/s"
    assert plain.value.to("cm**3/s").magnitude == 1.8439e-19
    assert plain.lower < plain.value < plain.upper
    assert (plain.bar, plain.numerical_bar) == (1.0, 5.2e-5)
    assert plain.value.to("m**3/s").magnitude == pytest.approx(1.8439e-25)
    recommended = constants.recommended
    assert recommended.value < plain.value
    assert recommended.lower == plain.lower
    assert (recommended.bar, recommended.numerical_bar) == (0.38, 5.2e-5)
    harmonic = constants.harmonic_tst
    assert harmonic.ln_value == math.log(1.8985e-20)
    assert (harmonic.bar, harmonic.numerical_bar) == (None, 7.9e-9)
    assert math.isnan(harmonic.lower.magnitude)
    assert math.isnan(harmonic.upper.magnitude)


def test_a_row_keeps_the_constants_it_has(document):
    constants = copy.deepcopy(CONSTANTS)
    constants["plain_instanton"] = None
    document["results"][0]["rate_constant"] = constants
    read = read_rate_report(document).rows[0].rate_constant
    assert read.plain_instanton is None
    assert read.recommended.bar == 0.38
    del constants["harmonic_tst"]
    with pytest.raises(ValueError, match="without the harmonic one"):
        read_rate_report(document)


def test_a_constant_below_the_range_of_the_numbers_keeps_its_logarithm(document):
    constants = copy.deepcopy(CONSTANTS)
    constants["plain_instanton"].update(
        value=0.0, lower=0.0, upper=None, ln_value=-1000.0
    )
    document["results"][0]["rate_constant"] = constants
    constant = read_rate_report(document).rows[0].rate_constant.plain_instanton
    assert constant.value.magnitude == 0.0
    assert math.isnan(constant.upper.magnitude)
    assert constant.ln_value == -1000.0


def test_a_refused_row_has_its_reason_and_no_rate(document):
    row = document["results"][0]
    row.update(
        status="refused",
        ln_kappa=None,
        formula=None,
        recommended=None,
        refusal={"kind": "orbit", "reason": "the orbit did not converge"},
    )
    row["stopping_bar"] = dict.fromkeys(row["stopping_bar"])
    report = read_rate_report(document)
    refused, colder = report.rows
    assert report.rated() == (colder,)
    assert refused.ln_kappa is None
    assert refused.bar is None
    assert refused.bar_parts == {}
    assert refused.refusal == "orbit: the orbit did not converge"
    assert refused.forces == 1393


def test_another_schema_is_refused(document):
    document["schema_version"] = REPORT_SCHEMA + 1
    with pytest.raises(ValueError, match="schema 2"):
        read_rate_report(document)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"temperature_k": 0.0}, "not positive"),
        ({"temperature_k": "150"}, "not a number"),
        ({"wall_seconds": math.inf}, "not finite"),
        ({"ln_kappa": None}, "neither a rate nor a refusal"),
        ({"status": None}, "no status"),
    ],
)
def test_a_row_that_contradicts_itself_is_refused(document, change, message):
    document["results"][0].update(change)
    with pytest.raises(ValueError, match=message):
        read_rate_report(document)


def test_counts_must_be_counts(document):
    document["results"][0]["evaluations"]["forces"] = -1
    with pytest.raises(ValueError, match="not a count"):
        read_rate_report(document)


def test_an_unknown_unit_is_refused(document):
    constants = copy.deepcopy(CONSTANTS)
    constants["unit"] = "furlong/fortnight"
    document["results"][0]["rate_constant"] = constants
    with pytest.raises(ValueError, match="unknown unit"):
        read_rate_report(document)


def one_row(document, kelvin, **changes):
    """The report with its first row alone, at another temperature."""
    copied = copy.deepcopy(document)
    copied["results"] = [{**copied["results"][0], "temperature_k": kelvin}]
    copied["provenance"].update(changes)
    return read_rate_report(copied)


def test_reports_of_one_calculation_join_into_one(document):
    reports = [
        one_row(document, 300.0),
        one_row(document, 250.0, git_sha="0123abc"),
        one_row(document, 200.0),
    ]
    joined = merge_rate_reports(iter(reports))
    kelvin = [row.temperature.to("kelvin").magnitude for row in joined.rows]
    assert kelvin == [300.0, 250.0, 200.0]
    assert [row["temperature_k"] for row in joined.raw["results"]] == kelvin
    assert joined.system == reports[0].system
    assert joined.crossover == reports[0].crossover
    assert joined.crate_version == reports[0].crate_version
    assert joined.git_sha == f"{reports[0].git_sha}, 0123abc"
    assert len(reports[0].raw["results"]) == 1
    again = read_rate_report(joined.raw)
    assert [row.ln_kappa for row in again.rows] == [row.ln_kappa for row in joined.rows]


def test_reports_of_two_calculations_do_not_join(document):
    other = copy.deepcopy(document)
    other["system"] = "another system"
    with pytest.raises(ValueError, match="differ in system: "):
        merge_rate_reports([read_rate_report(document), read_rate_report(other)])
    with pytest.raises(ValueError, match="no report to join"):
        merge_rate_reports([])
