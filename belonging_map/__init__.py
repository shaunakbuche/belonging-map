"""belonging-map: analyse "place a pin" school-climate surveys by zone and student group."""
from .zones import Zone, load_zones, assign_zone
from .analysis import zone_rates, group_gap, suppress_small_cells
from .synthetic import make_synthetic

__all__ = ["Zone", "load_zones", "assign_zone", "zone_rates", "group_gap",
           "suppress_small_cells", "make_synthetic"]
__version__ = "0.1.0"
