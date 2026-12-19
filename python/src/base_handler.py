"""
base_handler.py

Abstract base class for all pipeline blocks.
Implements the Chain of Responsibility pattern.
Context is a plain dict flowing through the chain.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional


class Handler(ABC):
    """
    Abstract base for all pipeline blocks.

    The shared context is a plain dict enriched by each block.
    Always end handle() with return self.pass_to_next(context).

    Example:
        class MyBlock(Handler):
            def handle(self, context: dict) -> dict:
                context["key"] = "value"
                return self.pass_to_next(context)
    """

    def __init__(self):
        self._next: Optional[Handler] = None

    def set_next(self, handler: Optional[Handler]) -> Optional[Handler]:
        self._next = handler
        return handler

    def pass_to_next(self, context: dict) -> dict:
        if self._next:
            return self._next.handle(context)
        return context

    @abstractmethod
    def handle(self, context: dict) -> dict:
        pass
