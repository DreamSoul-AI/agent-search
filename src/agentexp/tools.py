"""Tool factories return Inspect Tool instances; benchmark tools remain intact."""
from inspect_ai.tool import Tool, tool


def empty(*, params: dict) -> list[Tool]:
    if params:
        raise ValueError("empty tool factory accepts no parameters")
    return []


@tool
def add():
    async def execute(a: int, b: int) -> int:
        """Add two integers.

        Args:
            a: First integer.
            b: Second integer.
        """
        return a + b
    return execute


def arithmetic(*, params: dict) -> list[Tool]:
    if params:
        raise ValueError("arithmetic accepts no parameters")
    return [add()]
