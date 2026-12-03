"""Fault kinds as plug-ins: every module in this package declares ``KINDS``, and the registry is their union."""

import functools
import importlib
import pkgutil

from competition.sre_env.faults import FaultKind


@functools.cache
def registry() -> dict[str, FaultKind]:
    """Every kind by name; a module without ``KINDS`` or a name declared twice raises."""
    kinds: dict[str, FaultKind] = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        if not hasattr(module, "KINDS"):
            raise AttributeError(f"fault kind module {module.__name__} declares no KINDS")
        for kind in module.KINDS:
            if kind.name in kinds:
                raise ValueError(f"fault kind {kind.name!r} is declared twice")
            kinds[kind.name] = kind
    return dict(sorted(kinds.items()))


def get_kind(name: str) -> FaultKind:
    kinds = registry()
    if name not in kinds:
        raise KeyError(f"unknown fault kind {name!r}; known: {', '.join(kinds)}")
    return kinds[name]
