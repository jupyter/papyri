"""
CBOR roundtrip tests for IR nodes.

Gen writes IR as CBOR; ingest reads it back; the viewer reads the ingest
store (also CBOR) with its own decoder. If ``encoder.encode`` / ``decode``
lose information, every downstream step is wrong.

These tests pin the bridge between the gen and render steps on the Python
side. The viewer has its own tests for the JavaScript decoder
(``viewer/tests/ir-reader-cbor.test.ts``); this file guarantees that the
Python encoder produces what that decoder expects.
"""

from __future__ import annotations

from typing import Any

from papyri.nodes import (
    BulletList,
    Code,
    CrossRef,
    Emphasis,
    InlineCode,
    Link,
    ListItem,
    LocalRef,
    Paragraph,
    RefInfo,
    Section,
    Strong,
    Text,
    TocTree,
    encoder,
)


def _roundtrip(obj: object) -> Any:
    return encoder.decode(encoder.encode(obj))


def test_roundtrip_text() -> None:
    t = Text("hello")
    assert _roundtrip(t) == t


def test_roundtrip_refinfo() -> None:
    r = RefInfo(module="numpy", version="2.3.5", kind="module", path="numpy:linspace")
    out = _roundtrip(r)
    assert out == r
    assert out.module == "numpy"
    assert out.path == "numpy:linspace"


def test_roundtrip_localref() -> None:
    lr = LocalRef("docs", "tutorial/intro")
    assert _roundtrip(lr) == lr


def test_roundtrip_crossref_with_localref() -> None:
    ref = CrossRef(
        "Intro",
        reference=LocalRef("docs", "intro"),
        kind="docs",
    )
    out = _roundtrip(ref)
    assert isinstance(out, CrossRef)
    assert out.value == "Intro"
    assert isinstance(out.reference, LocalRef)
    assert out.reference.kind == "docs"
    assert out.reference.path == "intro"


def test_roundtrip_crossref_with_refinfo() -> None:
    ri = RefInfo("numpy", "2.3.5", "module", "numpy:linspace")
    ref = CrossRef("linspace", reference=ri, kind="module")
    out = _roundtrip(ref)
    assert isinstance(out.reference, RefInfo)
    assert out.reference == ri


def test_roundtrip_paragraph_with_mixed_children() -> None:
    p = Paragraph(
        children=[
            Text("A "),
            Emphasis([Text("italic")]),
            Text(" and a "),
            Strong([Text("bold")]),
            Text(" and "),
            InlineCode("code"),
            Text(" word."),
        ],
    )
    out = _roundtrip(p)
    assert isinstance(out, Paragraph)
    assert len(out.children) == 7
    # Round-tripping preserves both the types and the text content.
    assert isinstance(out.children[1], Emphasis)
    assert isinstance(out.children[3], Strong)
    assert isinstance(out.children[5], InlineCode)


def test_roundtrip_code_block() -> None:
    c = Code(value="print('hi')\n", execution_status=None)
    out = _roundtrip(c)
    assert isinstance(out, Code)
    assert out.value == "print('hi')\n"
    assert out.out == ""


def test_roundtrip_code_block_with_output() -> None:
    c = Code(value="print('hi')\n", execution_status="success", out="hi\n")
    out = _roundtrip(c)
    assert isinstance(out, Code)
    assert out.value == "print('hi')\n"
    assert out.execution_status == "success"
    assert out.out == "hi\n"


def test_roundtrip_link_preserves_url() -> None:
    link = Link(children=[Text("Python")], url="https://python.org/", title="home")
    out = _roundtrip(link)
    assert out.url == "https://python.org/"
    assert out.title == "home"
    assert out.children[0].value == "Python"


def test_roundtrip_bullet_list() -> None:
    bl = BulletList(
        ordered=False,
        start=1,
        children=[
            ListItem([Paragraph([Text("one")])]),
            ListItem([Paragraph([Text("two")])]),
        ],
    )
    out = _roundtrip(bl)
    assert isinstance(out, BulletList)
    assert len(out.children) == 2
    assert out.ordered is False


def test_roundtrip_section_preserves_target() -> None:
    # Narrative section anchor (Phase 4 B): the target label is used as the
    # HTML id by the viewer. Dropping it in encode/decode breaks in-page
    # navigation.
    sec = Section(
        children=[Paragraph([Text("body")])],
        title=(Text("My Section"),),
        level=1,
        target="my-anchor",
    )
    out = _roundtrip(sec)
    assert isinstance(out, Section)
    assert out.title == (Text("My Section"),)
    assert out.target == "my-anchor"
    assert out.level == 1


def test_roundtrip_toctree_nested() -> None:
    tt = TocTree(
        children=[
            TocTree(children=[], title="Chapter 1", ref=LocalRef("docs", "c1")),
            TocTree(children=[], title="Chapter 2", ref=LocalRef("docs", "c2")),
        ],
        title="Root",
        ref=LocalRef("docs", "index"),
    )
    out = _roundtrip(tt)
    assert isinstance(out, TocTree)
    assert out.title == "Root"
    assert len(out.children) == 2
    assert out.children[0].title == "Chapter 1"
    assert out.children[0].ref.path == "c1"


def test_encoder_decode_list_of_nodes() -> None:
    # Narrative docs are stored as a list of Section nodes; encode/decode a
    # list too, to cover the top-level container case.
    items = [
        Section([Paragraph([Text("a")])], (Text("Sec A"),), 1, None),
        Section([Paragraph([Text("b")])], (Text("Sec B"),), 1, None),
    ]
    out = _roundtrip(items)
    assert isinstance(out, list)
    assert len(out) == 2
    assert all(isinstance(s, Section) for s in out)
    assert [s.title for s in out] == [(Text("Sec A"),), (Text("Sec B"),)]


def test_encoder_is_byte_deterministic() -> None:
    # Encoding the same logical IR twice must produce identical bytes:
    # this is the property that makes CBOR files comparable across runs
    # (same source -> same hash). It relies on canonical=True in
    # Encoder.encode (RFC 8949 §4.2 sorts map keys).
    sec = Section(
        children=[Paragraph([Text("body")])],
        title=(Text("My Section"),),
        level=1,
        target="anchor",
    )
    assert encoder.encode(sec) == encoder.encode(sec)


def _unknown_directive() -> Any:
    from papyri.nodes import Directive, Paragraph

    return Directive(
        name="someunknowndirective",
        args=None,
        options={"k": "v"},
        value="body",
        children=[Paragraph([Text("body")])],
    )


def test_directive_roundtrips_through_json() -> None:
    # A Directive is a staging-only node: gen keeps it verbatim in the
    # lenient JSON bundle directory, so it must read back unchanged.
    sec = Section(
        children=[_unknown_directive()],
        title=(Text("Sec"),),
        level=1,
        target=None,
    )
    assert Section.from_json(sec.to_json()) == sec


def test_directive_has_no_cbor_form() -> None:
    # ...but it has no CBOR tag, so it structurally cannot be packed, alone
    # or nested; the error names the offending directive.
    import pytest

    from papyri.node_base import TAG_MAP, UnpackableNode
    from papyri.nodes import Directive

    assert Directive not in TAG_MAP
    d = _unknown_directive()
    with pytest.raises(UnpackableNode, match="someunknowndirective"):
        encoder.encode(d)
    sec = Section(children=[d], title=(Text("Sec"),), level=1, target=None)
    with pytest.raises(UnpackableNode, match="someunknowndirective"):
        encoder.encode(sec)


def test_serializer_raises_instead_of_writing_null_on_type_mismatch() -> None:
    # Regression: `node_serializer.serialize` had no terminal branch, so a
    # value that matched none of its cases fell off the end and returned
    # None implicitly. The field was then written to the bundle as JSON
    # `null` and its content was lost with no diagnostic.
    import pytest

    from papyri.node_serializer import serialize

    with pytest.raises(AssertionError, match="cannot serialize"):
        serialize(object(), Text)


def test_classvars_are_not_serialized() -> None:
    # ClassVar annotations describe the class, not the instance, so they
    # carry no IR. `serde.get_type_hints` filters them out; the node
    # serializer resolves its hints through the same helper, otherwise every
    # GeneratedDoc would grow a `sections` key holding JSON null.
    from papyri.doc import GeneratedDoc
    from papyri.node_serializer import gth

    assert "sections" in GeneratedDoc.__annotations__
    assert "sections" not in gth(GeneratedDoc)
