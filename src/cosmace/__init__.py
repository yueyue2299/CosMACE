"""CosMACE: the electrostatic potential on the COSMO cavity from a machine-learned model on frozen MACE-OMol
features; screening charges, σ-profile, cavity area / volume and dielectric energy follow exactly (COSMO protocol v5)."""

__version__ = "1.0.0"
MODEL_NAME = "CosMACE"

__all__ = ["predict", "Result", "load_cosmace", "build_surface", "solve", "relax", "__version__", "MODEL_NAME"]


def __getattr__(name):                      # lazy: `import cosmace` does not load torch / mace
    if name in ("predict", "Result"):
        from . import pipeline
        return getattr(pipeline, name)
    if name == "load_cosmace":
        from .model import load_cosmace
        return load_cosmace
    if name == "build_surface":
        from .surface import build_surface
        return build_surface
    if name == "solve":
        from .solver import solve
        return solve
    if name == "relax":
        from .optimize import relax
        return relax
    raise AttributeError(name)
