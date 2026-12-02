"""Fixed constants for the released TRACE method."""

TRACE_ROLES = frozenset({"thing", "stuff", "background"})

BLUR_KERNEL = 9
COUNTERFACTUAL_CONTRAST = 0.35
EPS = 1e-8
DEFAULT_TRACE_RELIABILITY = "two-view"
TRACE_RELIABILITY_MODES = ("two-view", "two-view-aligned", "three-view")
