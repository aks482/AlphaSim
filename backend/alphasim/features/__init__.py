"""Feature layer: specs, validation, and a workspace exposing validated features as fields."""

from alphasim.features.spec import CATEGORIES, UNITS, FeatureSpec, SpecError, features_dir, load_specs, parse_spec, save_spec
from alphasim.features.validate import preview_stats, validate, validate_all
from alphasim.features.workspace import Workspace, load_source

__all__ = [
    "CATEGORIES", "UNITS", "FeatureSpec", "SpecError", "Workspace", "features_dir", "load_source", "load_specs",
    "parse_spec", "preview_stats", "save_spec", "validate", "validate_all",
]
