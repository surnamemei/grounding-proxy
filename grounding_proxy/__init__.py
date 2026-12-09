"""Quote or Quiet (grounding-proxy): an assistant may say it did, checked or knows something only when a tool receipt in
the conversation backs it. Zero model, standard library only."""
from .checker import check, Report, Item
from .receipts import Session, outcome

__version__ = "0.1.0"
__all__ = ["check", "Report", "Item", "Session", "outcome", "__version__"]
