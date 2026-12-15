from . import adapt_net, task_net  # noqa: F401  (register the models)
from .registry import get_model

__all__ = ['get_model']
