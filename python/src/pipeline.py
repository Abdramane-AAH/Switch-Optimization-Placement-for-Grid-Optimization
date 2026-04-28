"""
pipeline.py

Fluent pipeline builder using the Chain of Responsibility pattern.

Usage:
    result = (
        Pipeline()
        .add(IEEELoader("ieee13"))
        .add(IndexMapper())
        .add(MonteCarloSimulator())
        .add(CSVExporter("data/output/"))
        .run()
    )
"""

from __future__ import annotations
from base_handler import Handler


class Pipeline:
    """
    Chains Handler blocks and runs them in order.

    Methods:
        add(handler) : add a block, returns self for chaining
        run(context)     : execute all blocks, returns final dict
        reset()      : clear all blocks
    """

    def __init__(self):
        self._handlers: list[Handler] = []

    def add(self, handler: Handler) -> Pipeline:
        self._handlers.append(handler)
        return self

    def run(self, context: dict | None = None) -> dict:
        if context is None:
            context = {}

        for i in range(len(self._handlers) - 1):
            self._handlers[i].set_next(self._handlers[i + 1])
        self._handlers[-1].set_next(None)
        return self._handlers[0].handle(context)

    def reset(self) -> Pipeline:
        self._handlers.clear()
        return self