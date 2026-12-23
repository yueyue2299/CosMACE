"""Command line: cosmace run | predict | download-omol | info."""
import argparse
import contextlib
import io
import sys
import warnings
from pathlib import Path


def _quiet_predict(*args, **kwargs):
    """predict() without the notices of torch and mace, which would bury the summary line and our warnings."""
    warnings.simplefilter("ignore")
    warnings.filterwarnings("default", module=r"cosmace\.omol")     # a MACE-OMol file other than the expected one
    with contextlib.redirect_stdout(io.StringIO()):
        from .pipeline import predict
        return predict(*args, **kwargs)


def _report(r, prefix, source, optimize, note=""):
    """Write the result files, one summary line on stdout and the warnings of the result on stderr."""
    from .io import save_result, write_xyz
    js, nz = save_result(r, prefix)
    if optimize:
        write_xyz(f"{prefix}_relaxed.xyz", r.elements, r.coords_A, "MACE-OMol relaxed")
    print(f"{source}: {len(r.surface)} segments, area {r.area_A2:.3f} Å², volume {r.volume_A3:.3f} Å³, "
          f"E_diel {r.E_diel_kcal:.4f} kcal/mol{note} -> {js}, {nz}")
    for w in r.meta["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)


def _predict(a):
    from .io import read_xyz
    el, xyz, _ = read_xyz(a.xyz)
    r = _quiet_predict(el, xyz, a.charge, optimize=a.optimize, n_orientations=a.orientations, device=a.device,
                       solver=a.solver, turbo=a.turbo, omol_path=a.omol_model,
                       allow_untrained_elements=a.allow_untrained_elements)
    _report(r, a.out or str(Path(a.xyz).with_suffix("")), a.xyz, a.optimize)


def _fail(message):
    print(message, file=sys.stderr)
    sys.exit(2)


def _run(a):
    from .card import CardError, read_card
    try:
        c = read_card(a.card)
    except CardError as e:
        _fail(str(e))
    try:
        r = _quiet_predict(c.elements, c.coords_A, c.charge, optimize=c.opt, n_orientations=1, device=a.device,
                           turbo=a.turbo)
    except (ValueError, FileNotFoundError) as e:     # odd electron count, untrained element, no MACE-OMol file
        _fail(f"{a.card}: {e}")
    _report(r, str(Path(a.card).with_suffix("")), a.card, c.opt, f", optimized: {'yes' if c.opt else 'no'}")


def _download(a):
    from .omol import ASL_NOTICE, download_omol
    if not a.accept_license:
        print(ASL_NOTICE + "\nRe-run with --accept-license to download.", file=sys.stderr)
        sys.exit(2)
    print(download_omol(a.dest, accept_license=True))


def _info(a):
    from . import MODEL_NAME, __version__
    from .model import WEIGHTS_FILE
    from .omol import OMOL_SHA256, omol_model_path
    from .surface import SYMBOLS
    import torch
    from importlib import resources
    w = torch.load(resources.files("cosmace").joinpath("data", WEIGHTS_FILE), map_location="cpu",
                   weights_only=True)
    print(f"cosmace {__version__}, model {MODEL_NAME}")
    print("trained elements:", " ".join(SYMBOLS[z] for z in w["config"]["atomic_numbers"]))
    try:
        print(f"MACE-OMol file: {omol_model_path()} (expected sha256 {OMOL_SHA256[:16]}…)")
    except FileNotFoundError as e:
        print(f"MACE-OMol file: not found — {e}")


TURBO_HELP = ("faster charge solve for large molecules (CG stopped at a relative residual of 1e-6 instead of 1e-10); "
              "molecules up to 12,000 cavity segments are solved exactly and do not change")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cosmace", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="σ-profile of a molecule from an input card (charge, optional opt, coords)")
    r.add_argument("card")
    r.add_argument("--device", default="cpu")
    r.add_argument("--turbo", action="store_true", help=TURBO_HELP)
    r.set_defaults(func=_run)
    p = sub.add_parser("predict", help="σ-profile of a molecule from an .xyz file")
    p.add_argument("xyz")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--optimize", action="store_true", help="relax with MACE-OMol first")
    p.add_argument("--orientations", type=int, default=1, help="average over N orientations (>= 9 for chains)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--solver", default="auto", choices=["auto", "lu", "cg"])
    p.add_argument("--turbo", action="store_true", help=TURBO_HELP)
    p.add_argument("--omol-model", default=None, help="MACE-OMol model file (default: $COSMACE_OMOL_MODEL or cache)")
    p.add_argument("--allow-untrained-elements", action="store_true")
    p.add_argument("--out", default=None, help="output prefix (default: the xyz path without extension)")
    p.set_defaults(func=_predict)
    d = sub.add_parser("download-omol", help="download the MACE-OMol model (ASL licence, non-commercial)")
    d.add_argument("--accept-license", action="store_true")
    d.add_argument("--dest", default=None)
    d.set_defaults(func=_download)
    i = sub.add_parser("info", help="version, trained elements, MACE-OMol file")
    i.set_defaults(func=_info)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
