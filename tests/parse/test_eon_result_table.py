"""Saddle summaries from eOn jobs with self-contained result tables."""

import math

import pytest

from chemparseplot.basetypes import DimerOpt, SpinID
from chemparseplot.parse.eon.saddle_search import _get_methods, parse_eon_saddle

pytestmark = pytest.mark.pure


def test_saddle_without_debug_log(tmp_path):
    (tmp_path / "config.ini").write_text("[Main]\njob = saddle_search\n")
    (tmp_path / "results.dat").write_text(
        "0 termination_reason\nSuccess termination_reason_text\n"
        "157 total_force_calls\n38 iterations\n"
        "-1.99520385e2 potential_energy_saddle\n"
        "-199.632814 potential_energy_reactant\n"
        "time_seconds 11.8157\n"
    )
    summary = parse_eon_saddle(tmp_path, SpinID(1, "singlet"))
    assert summary.success
    assert summary.barrier == pytest.approx(0.112429)
    assert summary.iter_steps == 38
    assert summary.pes_calls == 157
    assert summary.tot_time == pytest.approx(11.8157)
    assert math.isnan(summary.saddle_fmax)
    assert summary.method == "unspecified"


def test_incomplete_measurement_cannot_claim_a_barrier(tmp_path):
    (tmp_path / "results.dat").write_text(
        "0 termination_reason\n1 total_force_calls\n0 iterations\n"
        "0 potential_energy_saddle\n"
    )
    summary = parse_eon_saddle(tmp_path, SpinID(1, "singlet"))
    assert not summary.success
    assert math.isnan(summary.barrier)
    assert math.isnan(summary.init_energy)
    assert math.isnan(summary.tot_time)


def test_failed_job_preserves_status_without_a_log(tmp_path):
    (tmp_path / "results.dat").write_text("5 termination_reason\n")
    summary = parse_eon_saddle(tmp_path, SpinID(1, "singlet"))
    assert not summary.success
    assert summary.termination_status == "BAD_MAX_ITERATIONS"


def test_get_methods_missing_config_is_unspecified(tmp_path):
    assert _get_methods(tmp_path) == DimerOpt(
        saddle="unspecified",
        rot="n/a",
        trans="n/a",
    )


def test_get_methods_unset_min_mode_method_is_unspecified(tmp_path):
    (tmp_path / "config.ini").write_text("[Main]\njob = saddle_search\n")
    assert _get_methods(tmp_path) == DimerOpt(
        saddle="unspecified",
        rot="n/a",
        trans="n/a",
    )


def test_get_methods_dimer(tmp_path):
    (tmp_path / "config.ini").write_text(
        "[Saddle Search]\n"
        "min_mode_method = dimer\n"
        "[Dimer]\n"
        "opt_method = sd\n"
        "[Optimizer]\n"
        "opt_method = qm\n"
    )
    assert _get_methods(tmp_path) == DimerOpt(saddle="dimer", rot="sd", trans="qm")


def test_get_methods_with_movie_output(tmp_path):
    ini = tmp_path / "config.ini"
    text = (
        "[Debug]\nwrite_movies = yes\nwrite_movies_interval = 5\n"
        "[Saddle Search]\nmin_mode_method = dimer\n"
        "[Dimer]\nopt_method = sd\n[Optimizer]\nopt_method = qm\n"
    )
    ini.write_text(text)
    assert _get_methods(tmp_path) == DimerOpt(saddle="dimer", rot="sd", trans="qm")
    assert ini.read_text() == text


@pytest.mark.parametrize(
    "other", ["[Saddle Search]\nmin_mode_method = not_a_method", "write_movise = yes"]
)
def test_movie_output_keeps_config_validation(tmp_path, other):
    (tmp_path / "config.ini").write_text(f"[Debug]\nwrite_movies = true\n{other}\n")
    with pytest.raises(ValueError):
        _get_methods(tmp_path)


def test_get_methods_dimer_uses_historical_fallbacks(tmp_path):
    (tmp_path / "config.ini").write_text("[Saddle Search]\nmin_mode_method = dimer\n")
    assert _get_methods(tmp_path) == DimerOpt(saddle="dimer", rot="cg", trans="n/a")


def test_get_methods_improved_dimer(tmp_path):
    (tmp_path / "config.ini").write_text(
        "[Saddle Search]\n"
        "min_mode_method = improved_dimer\n"
        "[Dimer]\n"
        "opt_method = cg\n"
        "[Optimizer]\n"
        "opt_method = fire2\n"
    )
    assert _get_methods(tmp_path) == DimerOpt(
        saddle="improved_dimer",
        rot="cg",
        trans="fire2",
    )


def test_get_methods_gprdimer(tmp_path):
    (tmp_path / "config.ini").write_text(
        "[Saddle Search]\n"
        "min_mode_method = gprdimer\n"
        "[GPR Dimer]\n"
        "rotation_opt_method = fire\n"
        "translation_opt_method = lbfgs\n"
    )
    assert _get_methods(tmp_path) == DimerOpt(
        saddle="gprdimer",
        rot="fire",
        trans="lbfgs",
    )


def test_get_methods_gprdimer_unset_optimizers_are_na(tmp_path):
    (tmp_path / "config.ini").write_text("[Saddle Search]\nmin_mode_method = gprdimer\n")
    assert _get_methods(tmp_path) == DimerOpt(saddle="gprdimer", rot="n/a", trans="n/a")


def test_get_methods_invalid_min_mode_method(tmp_path):
    (tmp_path / "config.ini").write_text(
        "[Saddle Search]\nmin_mode_method = not_a_method\n"
    )
    with pytest.raises(ValueError):
        _get_methods(tmp_path)


def test_get_methods_lanczos_has_no_dimer_axes(tmp_path):
    (tmp_path / "config.ini").write_text("[Saddle Search]\nmin_mode_method = lanczos\n")
    assert _get_methods(tmp_path) == DimerOpt(
        saddle="lanczos",
        rot="n/a",
        trans="n/a",
    )


def test_get_methods_missing_config_does_not_import_rgconf(tmp_path, monkeypatch):
    def _boom():
        raise AssertionError("rgconf should stay lazy when config.ini is absent")

    monkeypatch.setattr(
        "chemparseplot.parse.eon.saddle_search._import_rgconf",
        _boom,
    )
    assert _get_methods(tmp_path) == DimerOpt(
        saddle="unspecified",
        rot="n/a",
        trans="n/a",
    )
