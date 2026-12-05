"""Minimal registry utility used to decouple builders from implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Registry:
    """Simple name-to-callable registry."""

    name: str
    _items: dict[str, Callable[..., Any]] = field(default_factory=dict)

    def register(self, key: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a callable under a string key."""

        def decorator(obj: Callable[..., Any]) -> Callable[..., Any]:
            self._items[key] = obj
            return obj

        return decorator

    def get(self, key: str) -> Callable[..., Any]:
        """Retrieve a callable by key."""

        if key not in self._items:
            raise KeyError(f"{key!r} is not registered in {self.name}")
        return self._items[key]
