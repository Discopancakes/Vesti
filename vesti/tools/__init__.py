"""Built-in tools, and the public surface plugins are written against.

Importing this package registers every built-in tool. Plugins import from here::

    from vesti.tools import ToolContext, ToolResult, obj, registry, required
"""

from . import (  # noqa: F401  (imported for side effects)
    delegate,
    documents,
    memory_tools,
    system,
    web,
)
from .base import (
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    obj,
    registry,
    required,
)

__all__ = [
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "obj",
    "registry",
    "required",
]
