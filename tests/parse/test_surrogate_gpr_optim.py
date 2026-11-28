"""gpr_optim record parser against cells cut from a real campaign."""

from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.surrogate import CampaignTable, SurrogateSearch
from chemparseplot.parse.surrogate.gpr_optim import (
    parse_gpr_optim_campaign,
    parse_gpr_optim_cell,
    parse_gprn_log,
    read_mlflow_metrics,
)

h5py = pytest.importorskip("h5py")

REC = Path(__file__).parent.parent / "fixtures" / "surrogate" / "record"
BAKER = REC / "baker" / "25_hcnh2"
OXIRANE = REC / "birkholz" / "16_oxirane"


def test_log_groups_tags_and_survives_interleaving():
    log = parse_gprn_log(BAKER / "band" / "gprn.log")
    assert {"gp_oie", "acq-pick", "ceiling"} <= set(log)
    outers = [d["outer"] for d in log["gp_oie"] if "max_gp_F" in d]
    assert outers[:3] == [0, 1, 2]
    last = log["acq-pick"][-1]
    assert last["outer"] == 5 and last["worst"] == 9  # cut at the interleaved tag


def test_mlflow_metrics_columns():
    run = next((REC / "mlruns").glob("*/*"))
    m = read_mlflow_metrics(run)
    assert set(m["dimer.force"]) == {"time_ms", "value", "step"}
    assert len(m["dimer.force"]["value"]) == len(m["dimer.oracle_calls"]["value"])


def test_two_ended_cell():
    s = parse_gpr_optim_cell(BAKER)
    assert isinstance(s, SurrogateSearch) and s.producer == "gpr_optim"
    assert s.cell.label == "25_hcnh2" and s.cell.search_calls == 58
    assert s.cell.index == 1 and s.cell.converged
    assert s.cell.ledger["initial"] == 18 and s.cell.ledger["total"] == 58
    h = s.search
    assert h.force_tolerance == pytest.approx(0.0514221)
    assert np.all(np.diff(h["outer"]) > 0)
    assert {"true_force", "surrogate_force", "n_train"} <= set(h.series)
    assert h.retained_cap == 128
    assert any(e.kind == "ceiling" for e in h.events)
    assert s.provenance["result.json"] and len(s.provenance["band/band.h5"]) == 64


def test_band_from_h5_marks_evaluated_images():
    b = parse_gpr_optim_cell(BAKER).band
    f = b.final
    assert f.n_images == 6 and f.climbing == 3
    assert f.coordinate[0] == 0 and np.all(np.diff(f.coordinate) > 0)
    assert f.evaluated.sum() == 3  # endpoints and one image coincide with rows
    assert np.all(np.isfinite(f.true_force[f.evaluated]))
    p = b.points
    assert len(p) == 13 and p.positions.shape == (13, 15)
    assert np.nanmin(p.coordinate) >= 0 and np.nanmax(p.coordinate) <= f.coordinate[-1]


def test_dimer_cell_from_mlflow():
    s = parse_gpr_optim_cell(OXIRANE)
    d = s.single_ended
    assert s.cell.method == "gprd" and s.cell.ledger["dimer"] == 846
    assert s.cell.ledger["total"] == 894
    assert d.oracle_calls[0] == 1 and np.all(np.diff(d.oracle_calls[:35]) > 0)
    assert d.curvature[1] < 0
    assert np.isfinite(d.curvature_measured).sum() == 2
    assert any(e.kind == "spectrum" for e in d.escape)


def test_campaign_table():
    t = parse_gpr_optim_campaign(REC)
    assert isinstance(t, CampaignTable)
    assert sorted(c.label for c in t.cells) == ["16_oxirane", "25_hcnh2"]
    assert t.tolerance == pytest.approx(0.0514221)
    assert t.to_frame().shape[0] == 2


def test_scaling_csv(tmp_path):
    from chemparseplot.parse.surrogate.gpr_optim import parse_scaling_csv

    wall = tmp_path / "w.csv"
    rows = ["cell,set,ranks,threads,repetition,stage,seconds,calls,partition"]
    for r, (ranks, thr, secs, calls) in enumerate(
        [(1, 1, (10, 12, 11), 50), (2, 2, (4, 5, 4.5), 60)]
    ):
        rows += [f"c,s,{ranks},{thr},{i + 1},pipeline,{v},,p" for i, v in enumerate(secs)]
        rows += [
            f"c,s,{ranks},{thr},{i + 1},search,{v - 1},{calls},p"
            for i, v in enumerate(secs)
        ]
        rows += [f"c,s,{ranks},{thr},{i + 1},band,1,5,p" for i in range(3)]
    wall.write_text("\n".join(rows) + "\n")
    cnt = tmp_path / "n.csv"
    cnt.write_text(
        "cell,set,ranks,threads,repetition,partition,passed\nc,s,2,2,1,p,False\nc,s,2,2,2,p,True\n"
    )
    t = parse_scaling_csv(wall, cnt)
    w, tm = t.series["c"]
    assert w.tolist() == [1, 4] and tm.tolist() == [11, 4.5]
    assert t.time_min["c"].tolist() == [10, 4] and t.time_max["c"].tolist() == [12, 5]
    assert t.capped["c"].tolist() == [False, True] and t.calls["c"].tolist() == [50, 60]


def test_pop_csv(tmp_path):
    from chemparseplot.parse.surrogate.gpr_optim import parse_pop_csv

    f = tmp_path / "p.csv"
    f.write_text(
        "cell,ranks,threads,repetition,lb,ce\n"
        "a,2,2,1,0.8,0.9\na,2,2,2,0.6,0.9\na,1,1,1,1,1\nb,1,1,1,0.5,0.5\n"
    )
    layouts, m = parse_pop_csv(f, ["lb", "ce"], cell="a")
    assert layouts == ["1x1", "2x2"]
    assert m["lb"].tolist() == pytest.approx([1.0, 0.7])
    with pytest.raises(ValueError, match="no column"):
        parse_pop_csv(f, ["zz"])


def test_pop_csv_refuses_a_cell_the_file_lacks_and_names_both_sides(tmp_path):
    from chemparseplot.parse.surrogate.gpr_optim import parse_pop_csv, pop_csv_cells

    f = tmp_path / "p.csv"
    f.write_text("cell,ranks,threads,lb\noxirane,1,1,1\noxirane,2,1,0.8\n")
    assert pop_csv_cells(f) == ["oxirane"]
    with pytest.raises(ValueError, match=r"no rows of cell '16_oxirane'.*\['oxirane'\]"):
        parse_pop_csv(f, ["lb"], cell="16_oxirane")
    # without a cell column the rows belong to whichever cell is asked for
    g = tmp_path / "q.csv"
    g.write_text("ranks,threads,lb\n1,1,1\n2,1,0.8\n")
    assert pop_csv_cells(g) is None
    layouts, m = parse_pop_csv(g, ["lb"], cell="16_oxirane")
    assert layouts == ["1x1", "2x1"] and m["lb"].tolist() == [1.0, 0.8]


def test_pop_factors_table(tmp_path):
    from chemparseplot.parse.surrogate.gpr_optim import parse_pop_factors

    f = tmp_path / "p.csv"
    f.write_text(
        "cell,ranks,threads,elapsed_s,parallel_eff,load_balance\n"
        "a,1,1,100,1.0,1.0\na,4,2,25,0.7,0.9\na,8,1,25,0.5,0.8\na,2,2,60,0.9,1.0\n"
    )
    t = parse_pop_factors(
        f,
        {"parallel_eff": "parallel efficiency", "load_balance": "load balance"},
        cell="a",
    )
    assert t.layouts == ["1x1", "2x2", "8x1", "4x2"]
    assert t.cores.tolist() == [1, 4, 8, 8]
    assert t.speedup().tolist() == pytest.approx([1.0, 100 / 60, 4.0, 4.0])
    assert t.efficiency().tolist() == pytest.approx([1.0, 100 / 240, 0.5, 0.5])
    assert list(t.metrics) == ["parallel efficiency", "load balance"]
    assert t.metrics["load balance"].tolist() == [1.0, 1.0, 0.8, 0.9]
    with pytest.raises(ValueError, match="no column"):
        parse_pop_factors(f, ["parallel_eff"], time="wall_s", cell="a")


def test_components_csv(tmp_path):
    from chemparseplot.parse.surrogate.gpr_optim import parse_components_csv

    f = tmp_path / "c.csv"
    f.write_text(
        "cell,ranks,threads,repetition,component,seconds\n"
        "a,4,2,1,total,100\na,4,2,1,oracle,30\na,4,2,1,fits,20\n"
        "a,4,2,2,total,110\na,4,2,2,oracle,34\na,4,2,2,fits,20\n"
        "a,1,1,1,total,300\na,1,1,1,oracle,60\n"
    )
    t = parse_components_csv(f)
    assert t.components == ["oracle", "fits"] and t.cells == ["a"]
    assert t.layouts["a"] == ["1x1", "4x2"]
    assert t.parts[("a", "4x2")] == {"oracle": 32.0, "fits": 20.0}
    assert t.total[("a", "4x2")] == 105.0
    assert t.unattributed("a", "4x2") == pytest.approx(53.0)
    assert t.fractions("a", "4x2")["oracle"] == pytest.approx(32 / 105)
    b = t.amdahl_bounds("a", "4x2")
    assert b["oracle"] == pytest.approx(1 / (1 - 32 / 105))
    assert b["unattributed"] == pytest.approx(105 / 52)
    assert t.parts[("a", "1x1")] == {"oracle": 60.0}
    with pytest.raises(
        ValueError, match=r"no rows of cell\(s\) \['zz'\]; its cells are \['a'\]"
    ):
        parse_components_csv(f, cells=["zz"])
    f.write_text("cell,ranks,threads,repetition,component,seconds\na,4,2,1,oracle,30\n")
    with pytest.raises(ValueError, match="no 'total' component row"):
        parse_components_csv(f)
    f.write_text("cell,component\na,x\n")
    with pytest.raises(ValueError, match="lacks column"):
        parse_components_csv(f)


def test_band_from_readcon_output_matches_the_h5(tmp_path):
    """A current run keeps its band in band.con and its training set in
    obs-archive/training; the reader gives the band the old band.h5 gave."""
    pytest.importorskip("readcon")
    readcon_db = pytest.importorskip("readcon_db")
    if not hasattr(readcon_db, "ObservationArchive"):
        pytest.skip("readcon-db without the Python archive writer")
    import shutil

    from chemparseplot.parse.surrogate.gpr_optim import read_atom_types
    from chemparseplot.parse.trajectory.band_h5 import (
        read_band,
        read_observations,
        write_band_con,
        write_observation_archive,
    )

    cell = tmp_path / "baker" / "25_hcnh2"
    shutil.copytree(BAKER, cell)
    h5 = cell / "band" / "band.h5"
    numbers = read_atom_types(cell / "saddle" / "pos.con", 5)
    band = read_band(h5, atomic_numbers=numbers, cell=[30.0, 30.0, 30.0])
    obs = read_observations(h5, atomic_numbers=numbers, cell=[30.0, 30.0, 30.0])
    write_band_con(band, cell / "band" / "band.con")
    write_observation_archive(obs, cell / "band" / "obs-archive" / "training")
    old = parse_gpr_optim_cell(BAKER).band
    h5.unlink()
    s = parse_gpr_optim_cell(cell)
    new = s.band
    assert "band/band.con" in s.provenance and "band/band.h5" not in s.provenance
    np.testing.assert_allclose(new.final.energy, old.final.energy)
    np.testing.assert_allclose(new.final.coordinate, old.final.coordinate, atol=1e-8)
    assert new.final.climbing == old.final.climbing == 3
    assert len(new.points) == len(old.points) == 13
    assert new.final.evaluated.sum() == old.final.evaluated.sum()
    np.testing.assert_array_equal(new.numbers, numbers)
