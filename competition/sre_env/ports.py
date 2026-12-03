"""Port placeholders: a spec names ports as ``{{port0}}``, ``{{port1}}``, ... and the environment fills them per episode.

Episodes, including every attempt at one ticket, can share a sandbox and its network, so no port is fixed by the ticket.
Reserve ports below the kernel's ephemeral range (32768 and up on Linux): a client connection holding such a port
blocks a later service from binding it, which no check before the start can see.
"""

import re

PLACEHOLDER = re.compile(r"\{\{port(\d+)\}\}")


def placeholder_indices(value) -> set[int]:
    """Every port index a string, list or dict (values only) refers to."""
    if isinstance(value, str):
        return {int(index) for index in PLACEHOLDER.findall(value)}
    if isinstance(value, dict):
        return set().union(*(placeholder_indices(item) for item in value.values()))
    if isinstance(value, list | tuple):
        return set().union(*(placeholder_indices(item) for item in value))
    return set()


def ports_needed(spec: dict) -> int:
    """How many distinct ports the episode must reserve: the highest index used, plus one."""
    indices = placeholder_indices(spec) | {service["port"] for service in spec["services"]}
    return max(indices) + 1


def fill_ports(value, ports: list[int]):
    """A copy of ``value`` with every placeholder replaced; dict keys are left as they are."""
    if isinstance(value, str):

        def replace(match: re.Match) -> str:
            index = int(match.group(1))
            if index >= len(ports):
                raise IndexError(f"placeholder {match.group(0)} needs at least {index + 1} ports, got {len(ports)}")
            return str(ports[index])

        return PLACEHOLDER.sub(replace, value)
    if isinstance(value, dict):
        return {key: fill_ports(item, ports) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [fill_ports(item, ports) for item in value]
    return value
