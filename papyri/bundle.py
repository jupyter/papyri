"""Top-level IR object for a single DocBundle.

A ``Bundle`` is a regular ``Node``: its fields are typed, it has a CBOR tag,
it serialises through the same ``encoder`` machinery as every other node,
and ``Node.validate()`` catches mis-typed fields without any pack-specific
validator. This is the unit that ``papyri pack`` produces and that the
viewer (or eventual hosted service) consumes.

Layout — all fields are positional in CBOR (see ``node_base.Node.cbor``),
so ``pack_format_version`` and ``ir_schema_version`` come first to make
forward-compatibility peeks cheap.

``BundleManifest`` mirrors the on-disk ``papyri.json`` format (human-readable
JSON written by ``papyri gen``).  It is the typed bridge between the JSON
staging area and the fully-typed ``Bundle`` Node that ``papyri pack`` produces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

from .doc import GeneratedDoc
from .node_base import Node, UnpackableNode, find_untagged_nodes, register
from .nodes import Section, TocTree

PACK_FORMAT_VERSION = 1
IR_SCHEMA_VERSION = 1


@dataclass
class BundleManifest:
    """Typed representation of ``papyri.json`` — the per-bundle manifest.

    All optional fields default to empty strings / empty dicts so callers
    can assign them unconditionally after reading from JSON.  ``extra``
    collects any unrecognised scalar keys from ``papyri.json`` so they
    survive the pack round-trip as ``Bundle.extra``.
    """

    module: str
    version: str
    summary: str = ""
    github_slug: str = ""
    tag: str = ""
    logo: str = ""
    aliases: dict[str, str] = field(default_factory=dict)
    extra: dict[str, str] = field(default_factory=dict)


@register(4070)
class Bundle(Node):
    pack_format_version: int
    ir_schema_version: int
    module: str
    version: str
    summary: str
    github_slug: str
    tag: str
    logo: str
    aliases: dict[str, str]
    extra: dict[str, str]
    api: dict[str, GeneratedDoc]
    narrative: dict[str, GeneratedDoc]
    examples: dict[str, Section]
    assets: dict[str, bytes]
    toc: tuple[TocTree, ...]

    def validate(self) -> Self:
        # ``Bundle`` is the packed root: what ``papyri pack`` CBOR-encodes.
        # The node classes below it are shared with the lenient bundle
        # directory, whose unions also admit staging-only nodes (an unhandled
        # ``Directive``). Those have no CBOR tag, so the encoder could never
        # emit them; reject them here, all at once and with their paths.
        leftovers = find_untagged_nodes(self)
        if leftovers:
            shown = "\n".join(
                f"  {path}: {node._no_wire_form()}" for path, node in leftovers[:20]
            )
            more = f"\n  (+{len(leftovers) - 20} more)" if len(leftovers) > 20 else ""
            raise UnpackableNode(
                f"bundle {self.module} {self.version} contains {len(leftovers)} "
                f"staging-only node(s) with no packed form:\n{shown}{more}"
            )
        return super().validate()
