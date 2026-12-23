import json
import subprocess
import sys
import warnings

import numpy as np
import pytest

import cosmace
from cosmace import cli
from cosmace.io import read_xyz, write_xyz

WATER = (["O", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.2400, 0.9279, 0.0]]))
AMMONIUM = (["N", "H", "H", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.593, 0.593, 0.593], [-0.593, -0.593, 0.593],
                                                 [-0.593, 0.593, -0.593], [0.593, -0.593, -0.593]]))


def test_water_end_to_end():
    r = cosmace.predict(*WATER)
    assert np.isfinite(r.V).all() and abs(r.q.sum()) < 1e-10
    assert r.profile.sum() == pytest.approx(r.surface.area_A.sum(), rel=1e-12)
    assert r.profile.sum() == pytest.approx(r.area_A2, rel=1e-12)
    assert 30 < r.area_A2 < 60 and 15 < r.volume_A3 < 40
    assert -15 < r.E_diel_kcal < -3                       # water: strongly polar
    hb = r.profile[r.sigma_grid > 0.0084].sum()            # acceptor (O lone pairs) region is populated
    assert hb > 1.0
    assert r.meta["warnings"] == []
    assert {k: len(v) for k, v in r.profiles.items()} == {"2002": 101, "2010": 303, "DHB": 202}
    for p in r.profiles.values():
        assert p.sum() == pytest.approx(r.area_A2, rel=1e-12)
    assert r.profiles["2010"][101:202].sum() > 1.0 and r.profiles["DHB"][101:].sum() > 1.0   # OH / HB levels


def test_untypable_element_gives_2002_profile_only():
    with pytest.warns(UserWarning, match="no 2010 / DHB profiles"):
        r = cosmace.predict(["Li", "F"], [[0.0, 0.0, 0.0], [1.56, 0.0, 0.0]])
    assert list(r.profiles) == ["2002"]


def test_orientations_average():
    r1 = cosmace.predict(*WATER, n_orientations=1)
    r3 = cosmace.predict(*WATER, n_orientations=3)
    assert r3.n_orientations == 3 and np.abs(r3.profile - r1.profile).sum() > 0
    assert "rotation_seed" in r3.meta and "rotation_seed" not in r1.meta
    # the cavity discretisation is tied to the lab frame: bin-level profile noise is large for a molecule as small as
    # water (L1 0.2-0.4 between orientations), rotation-invariant quantities agree closely
    assert r3.E_diel_kcal == pytest.approx(r1.E_diel_kcal, abs=0.05)
    assert r3.area_A2 == pytest.approx(r1.area_A2, rel=0.01)
    m2 = lambda r: (r.profile * r.sigma_grid ** 2).sum() / r.profile.sum()
    assert m2(r3) == pytest.approx(m2(r1), rel=0.03)


def test_cation():
    r = cosmace.predict(*AMMONIUM, charge=1)
    assert r.q.sum() == pytest.approx(-1.0, abs=1e-10)
    assert r.E_diel_kcal < -50                              # Born-like solvation of a cation
    assert r.profile[r.sigma_grid < 0].sum() > 0.8 * r.profile.sum()   # negative screening charge dominates


def test_relax_water():
    xyz, info = cosmace.relax(WATER[0], WATER[1] * 1.05)
    assert info["converged"] and info["fmax_eV_A"] < 1e-3 and info["time_s"] > 0
    d = np.linalg.norm(xyz[1] - xyz[0])
    assert 0.93 < d < 0.99


def test_cli(tmp_path):
    f = tmp_path / "water.xyz"
    write_xyz(f, *WATER, "water")
    el, xyz, _ = read_xyz(f)
    assert el == WATER[0] and np.allclose(xyz, WATER[1])
    out = tmp_path / "res" / "w"
    subprocess.run([sys.executable, "-m", "cosmace.cli", "predict", str(f), "--orientations", "2", "--out", str(out)],
                   check=True)
    js = json.loads((tmp_path / "res" / "w.json").read_text())
    assert js["model"] == "CosMACE" and len(js["profiles_A2"]["2002"]) == 101 and js["n_orientations"] == 2
    assert js["sigma_grid"][:3] == [-0.05, -0.049, -0.048] and js["sigma_grid"][5] == -0.045
    assert not any("sd" in k for k in js) and list(js["profiles_A2"]) == ["2002", "2010", "DHB"]
    assert {k: {n: len(p) for n, p in v.items()} for k, v in js["profiles_A2"].items() if k != "2002"} == \
        {"2010": {"nhb": 101, "OH": 101, "OT": 101}, "DHB": {"nhb": 101, "HB": 101}}
    assert len((tmp_path / "res" / "w.json").read_text().splitlines()) < 60           # one line per array
    assert "time_s" not in js and js["meta"]["time_s"]["mace_omol_relax"] is None and js["meta"]["time_s"]["cosmace"] > 0
    z = np.load(tmp_path / "res" / "w.npz")
    assert js["profiles_A2"]["2010"]["OT"] == pytest.approx(z["profile_2010_A2"][202:].tolist(), abs=1e-12)
    assert z["V_volt"].shape == z["segment_area_A2"].shape
    info = subprocess.run([sys.executable, "-m", "cosmace.cli", "info"], check=True, capture_output=True, text=True)
    assert "model CosMACE\n" in info.stdout and "Sb" in info.stdout


def test_relaxation_not_converged_warns_with_fmax(monkeypatch):
    info = dict(converged=False, steps=5000, fmax_eV_A=0.0123, energy_eV=-1.0, fmax_target=1e-3, dtype="float64")
    monkeypatch.setattr("cosmace.optimize.relax", lambda el, xyz, q, **k: (np.asarray(xyz, float), info))
    with pytest.warns(UserWarning, match="did not converge"):
        r = cosmace.predict(*WATER, optimize=True)
    assert r.meta["optimized"] is True
    assert r.meta["warnings"] == ["MACE-OMol relaxation did not converge: fmax 1.23e-02 eV/Å after 5000 steps "
                                  "(target 0.001 eV/Å)"]
    assert cosmace.predict(*WATER).meta["optimized"] is False


CARD = "charge {q}\n{opt}coords\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.2400 0.9279 0.0\nend\n"


def card(tmp_path, q=0, opt=""):
    f = tmp_path / "water.inp"
    f.write_text(CARD.format(q=q, opt=opt))
    return f


def names(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir())


def test_run_card_is_predict_with_one_orientation(tmp_path, capsys):
    x = tmp_path / "x.xyz"
    write_xyz(x, *WATER)
    cli.main(["run", str(card(tmp_path))])
    assert "optimized: no ->" in capsys.readouterr().out
    cli.main(["predict", str(x), "--orientations", "1"])
    assert "optimized" not in capsys.readouterr().out
    a, b = (json.loads((tmp_path / n).read_text()) for n in ("water.json", "x.json"))
    assert a["profiles_A2"]["2002"] == pytest.approx(b["profiles_A2"]["2002"], abs=1e-10)
    assert a["n_orientations"] == 1 and a["meta"]["optimized"] is False
    assert (tmp_path / "water.npz").exists() and not (tmp_path / "water_relaxed.xyz").exists()


def test_run_card_with_opt(tmp_path, capsys):
    cli.main(["run", str(card(tmp_path, opt="opt\n"))])
    assert "optimized: yes ->" in capsys.readouterr().out
    js = json.loads((tmp_path / "water.json").read_text())
    assert js["meta"]["optimized"] is True and js["meta"]["relax"]["converged"]
    t = js["meta"]["time_s"]
    assert t["mace_omol_relax"] > 0 and t["cosmace"] > 0 and "time_s" not in js["meta"]["relax"]
    assert (tmp_path / "water_relaxed.xyz").exists()


def test_run_not_converged_keeps_results(tmp_path, capsys, monkeypatch):
    info = dict(converged=False, steps=5000, fmax_eV_A=0.0123, energy_eV=-1.0, fmax_target=1e-3, dtype="float64")
    monkeypatch.setattr("cosmace.optimize.relax", lambda el, xyz, q, **k: (np.asarray(xyz, float), info))
    cli.main(["run", str(card(tmp_path, opt="opt\n"))])
    assert "WARNING: MACE-OMol relaxation did not converge: fmax 1.23e-02" in capsys.readouterr().err
    assert "fmax 1.23e-02" in json.loads((tmp_path / "water.json").read_text())["meta"]["warnings"][0]
    assert names(tmp_path) == ["water.inp", "water.json", "water.npz", "water_relaxed.xyz"]


def test_run_bad_card_writes_nothing(tmp_path, capsys):
    f = tmp_path / "bad.inp"
    f.write_text("charge 0\ncoords\nO 0 0\nend\n")
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(f)])
    assert e.value.code == 2 and capsys.readouterr().err.startswith(f"{f}:3: ")
    assert names(tmp_path) == ["bad.inp"]


def test_run_odd_electrons_is_one_line(tmp_path, capsys):
    f = card(tmp_path, q=1)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(f)])
    err = capsys.readouterr().err
    assert e.value.code == 2 and err.count("\n") == 1 and "odd number of electrons" in err
    assert names(tmp_path) == ["water.inp"]


def test_run_missing_omol_is_one_line(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("cosmace.pipeline._MODELS", {})
    monkeypatch.setenv("COSMACE_OMOL_MODEL", str(tmp_path / "none.model"))
    with pytest.raises(SystemExit) as e:
        cli.main(["run", str(card(tmp_path))])
    err = capsys.readouterr().err
    assert e.value.code == 2 and err.count("\n") == 1 and "does not exist" in err


def test_run_output_is_clean(tmp_path):
    p = subprocess.run([sys.executable, "-m", "cosmace.cli", "run", str(card(tmp_path, opt="opt\n"))], check=True,
                       capture_output=True, text=True)
    assert p.stdout.count("\n") == 1 and "optimized: yes" in p.stdout
    assert p.stderr == ""


def test_quiet_predict_keeps_only_our_warning(tmp_path, capsys, monkeypatch):
    from cosmace.omol import check_omol_file
    other = tmp_path / "other.model"
    other.write_bytes(b"x")

    def fake(*a, **k):
        print("notice of a dependency")
        warnings.warn_explicit("deprecated", FutureWarning, "jit.py", 1, module="torch.jit")
        warnings.warn_explicit("printed by _report", UserWarning, "pipeline.py", 1, module="cosmace.pipeline")
        check_omol_file(other)
        return "result"
    monkeypatch.setattr("cosmace.pipeline.predict", fake)
    with warnings.catch_warnings(record=True) as seen:
        assert cli._quiet_predict() == "result"
    assert capsys.readouterr().out == ""
    assert len(seen) == 1 and "has sha256" in str(seen[0].message)


def test_predict_reports_warnings_once(tmp_path, capsys):
    x = tmp_path / "lif.xyz"
    write_xyz(x, ["Li", "F"], np.array([[0.0, 0.0, 0.0], [1.56, 0.0, 0.0]]))
    cli.main(["predict", str(x)])
    assert capsys.readouterr().err.count("WARNING: no 2010 / DHB profiles") == 1


def test_turbo_leaves_lu_unchanged_and_is_recorded():
    a = cosmace.predict(*WATER)
    b = cosmace.predict(*WATER, turbo=True)
    assert a.meta["turbo"] is False and a.meta["cg_rtol"] == 1e-10
    assert b.meta["turbo"] is True and b.meta["cg_rtol"] == 1e-6 and b.meta["solver_used"] == "lu"
    np.testing.assert_array_equal(a.profile, b.profile)
    assert a.E_diel_kcal == b.E_diel_kcal


def test_turbo_cg_close_to_default():
    a = cosmace.predict(*WATER, solver="cg")
    b = cosmace.predict(*WATER, solver="cg", turbo=True)
    assert b.meta["solver_used"] == "cg" and b.meta["cg_rtol"] == 1e-6
    assert np.abs(b.profile - a.profile).sum() / a.profile.sum() <= 1e-4
    assert b.E_diel_kcal == pytest.approx(a.E_diel_kcal, abs=0.01)


def test_turbo_flag(tmp_path, capsys):
    x = tmp_path / "x.xyz"
    write_xyz(x, *WATER)
    cli.main(["predict", str(x), "--turbo"])
    cli.main(["run", str(card(tmp_path)), "--turbo"])
    cli.main(["predict", str(x), "--out", str(tmp_path / "plain")])
    for n, on in (("x.json", True), ("water.json", True), ("plain.json", False)):
        meta = json.loads((tmp_path / n).read_text())["meta"]
        assert meta["turbo"] is on and meta["cg_rtol"] == (1e-6 if on else 1e-10), n
