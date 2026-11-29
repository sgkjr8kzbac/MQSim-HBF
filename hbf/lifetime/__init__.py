"""HBF lifetime modelling: geometry, clocks, closed-form curves, event simulation, and CLI."""
from .analytic import analytic
from .geometry import geometry_for
from .sim import SimOptions, simulate

__all__ = ["SimOptions", "analytic", "geometry_for", "simulate"]
