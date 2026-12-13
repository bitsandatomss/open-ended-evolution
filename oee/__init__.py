"""Open-ended evolution / causal self-replication research harness."""

from .engine import Engine, Trajectory
from .patterns import HIGHLIFE_REPLICATOR, parse_rle, pattern_state, random_soup
from .rules import Rule
from .tessellation import Tessellation, get_tessellation, hex_grid, square, triangular

__all__ = [
    "Engine",
    "Trajectory",
    "Rule",
    "Tessellation",
    "get_tessellation",
    "square",
    "hex_grid",
    "triangular",
    "HIGHLIFE_REPLICATOR",
    "parse_rle",
    "pattern_state",
    "random_soup",
]

__version__ = "0.1.0"
