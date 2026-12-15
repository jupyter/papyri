from __future__ import annotations

import copy
import functools
import itertools
import logging
from collections.abc import Callable, Iterator
from textwrap import dedent, indent
from typing import Any

import tree_sitter
import tree_sitter_rst as _tree_sitter_rst

from . import errors
from .nodes import (
    Blockquote,
    BulletList,
    Citation,
    CitationReference,
    Code,
    Comment,
    DefList,
    DefListItem,
    Emphasis,
    FieldList,
    FieldListItem,
    Footnote,
    FootnoteReference,
    InlineCode,
    InlineRole,
    ListItem,
    Options,
    Paragraph,
    Section,
    Strong,
    SubstitutionDef,
    SubstitutionRef,
    Target,
    Text,
    ThematicBreak,
    Unimplemented,
    UnprocessedDirective,
    compress_word,
    inline_nodes,
)
from .nodes import (
    Node as _IRNode,
)

parser = tree_sitter.Parser(tree_sitter.Language(_tree_sitter_rst.language()))
allowed_adorn = "=-`:.'\"~^_*+#<>"

log = logging.getLogger("papyri")


class Node:
    """
    A wrapper around tree sitter Nodes to slightly modify behavior.

    In particular we want to be able to extract whitespace information,
    which is made hard by tree sitter.

    So we intercept iterating through children, and if the bytes start/stop
    don't match, we insert a fake Whitespace node that has similar api to tree
    sitter official nodes.
    """

    def tree(self, bytes: bytes) -> str:
        return (
            self._repr(bytes)
            + indent("\n" + "\n".join([x.tree(bytes) for x in self.children]), "   ")
        ).rstrip()

    @property
    def children(self) -> list[Whitespace | Node]:
        if not self._with_whitespace:
            return [Node(n, _with_whitespace=False) for n in self.node.children]

        current_byte = self.start_byte
        current_point = self.start_point

        new_nodes: list[Whitespace | Node] = []
        if self.node.children:
            for n in self.node.children:
                if n.start_byte != current_byte:
                    # value = self._bytes[current_byte:n.start_byte]
                    # assert value == b' ', (value, b' ', n)
                    new_nodes.append(
                        Whitespace(
                            current_byte, n.start_byte, current_point, n.start_point
                        )
                    )
                current_byte = n.end_byte
                current_point = n.end_point
                new_nodes.append(Node(n))

            if current_byte != self.end_byte:
                new_nodes.append(
                    Whitespace(
                        current_byte, self.end_byte, self.start_point, self.end_point
                    )
                )
        return new_nodes

    def _repr(self, bytes: bytes) -> str:
        return repr(self.node) + bytes[self.start_byte : self.end_byte].decode()

    def __repr__(self) -> str:
        return f"<ts.Node {self.node.type}>"

    def with_whitespace(self) -> Node:
        return Node(self.node, _with_whitespace=True)

    def without_whitespace(self) -> Node:
        return Node(self.node, _with_whitespace=False)

    @property
    def start_point(self) -> tuple[int, int]:
        return self.node.start_point  # type: ignore[no-any-return]

    @property
    def end_point(self) -> tuple[int, int]:
        return self.node.end_point  # type: ignore[no-any-return]

    @property
    def start_byte(self) -> int:
        return self.node.start_byte  # type: ignore[no-any-return]

    @property
    def end_byte(self) -> int:
        return self.node.end_byte  # type: ignore[no-any-return]

    @property
    def type(self) -> str:
        return self.node.type  # type: ignore[no-any-return]

    def __init__(self, node: Any, *, _with_whitespace: bool = True) -> None:
        self.node = node
        self._with_whitespace = _with_whitespace


class Whitespace(Node):
    def __init__(
        self,
        byte_start: int,
        byte_end: int,
        start_point: tuple[int, int],
        end_point: tuple[int, int],
    ) -> None:
        self._start_byte = byte_start
        self._end_byte = byte_end
        self._end_point = end_point
        self._start_point = start_point

    @property
    def start_point(self) -> tuple[int, int]:
        return self._start_point

    @property
    def end_point(self) -> tuple[int, int]:
        return self._end_point

    @property
    def children(self) -> list[Whitespace | Node]:
        return []

    @property
    def start_byte(self) -> int:
        return self._start_byte

    @property
    def end_byte(self) -> int:
        return self._end_byte

    def __repr__(self) -> str:
        return f'<Node kind="whitespace", start_point={self.start_point}, end_point={self.end_point}>'

    @property
    def type(self) -> str:
        return "whitespace"


# Tree-sitter node types whose children are inline content. An ERROR node
# under one of these becomes plain ``Text``; anywhere else it is block-level.
_INLINE_PARENTS = frozenset(
    {"paragraph", "term", "classifier", "title", "line", "attribution"}
)


class TSVisitor:
    """
    Tree sitter Visitor

    Walk the tree sitter tree and convert each node into our kind of internal node.

    """

    _bytes: bytes
    _section_levels: dict[str, int]
    _targets: list[str]
    warnings: list[str]

    def __init__(self, buf: bytes, /):
        """
        A tree-visitor for TreeSitter nodes to convert into Papyri nodes.

        Parameters
        ----------
        buf: bytes
            bytes buffer of the document  parsed by tree-sitter.

        The visitor never logs: it depends only on ``buf`` so its output can
        be cached by text. Diagnostics are queued on ``warnings`` and
        re-emitted by :func:`parse` with the caller's qa on every call.
        """
        self._bytes = buf
        self._section_levels = {}
        self._targets = []
        self.warnings = []

    def _warn(self, fmt: str, *args: Any) -> None:
        self.warnings.append(fmt % args if args else fmt)

    def as_text(self, node: Node) -> str:
        """
        Utility function to extract the original text for a given node.
        """
        return self._bytes[node.start_byte : node.end_byte].decode()

    def visit_document(self, node: Node) -> list[Any]:
        new_node = node.without_whitespace()
        items = self.visit(new_node)
        res = [x for x in items if not isinstance(x, Whitespace)]
        return res

    def _compressor(self, nodes: list[Any]) -> list[Any]:
        """
        This is currently a workaround of a tree-sitter limitations.
        List cannot have blank lines between them, so we end up with
        multiple XxxxList, instead of one XxxxList with many items.
        """

        acc = []
        current = None
        for n in nodes:
            if isinstance(n, (FieldList, DefList, BulletList)):
                if current is None:
                    current = n
                elif type(current) is type(n):
                    current.children = (*current.children, *n.children)
                else:
                    acc.append(current)
                    current = None
                    acc.append(n)

            else:
                if current:
                    acc.append(current)
                    current = None
                acc.append(n)
        if current:
            acc.append(current)

        return acc

    def _targetify(self, acc: list[Any]) -> list[Any]:
        """
        Here we look for targets, and if they are just
        before a section
        """
        nacc = []
        for i, a in enumerate(acc):
            if (
                isinstance(a, Target)
                and i + 1 < len(acc)
                and isinstance(acc[i + 1], Section)
            ):
                target_name = a.label
                sec = acc[i + 1]
                acc[i + 1] = Section(
                    children=sec.children,
                    title=sec.title,
                    level=sec.level,
                    target=target_name,
                )
                self._targets.append(target_name)
                continue

            nacc.append(a)

        return nacc

    def visit(self, node: Node) -> list[Any]:
        acc: list[Any] = []
        if node.type == "ERROR":
            return self.visit_ERROR(node)
        for c in node.children:
            # c=<ts.Node directive>
            kind = c.type
            if kind == "::":
                if acc and isinstance(acc[-1], inline_nodes):
                    acc.append(Text(":"))
                # else:
                #    assert False
                continue
            if not hasattr(self, "visit_" + kind):
                raise ValueError(
                    f"visit_{kind} not found while visiting {node}::\n{self.as_text(c)!r}"
                )
            meth = getattr(self, "visit_" + kind)
            new_children = meth(c)
            acc.extend(new_children)
        acc = self._compressor(acc)
        acc = self._targetify(acc)
        return acc

    def visit_citation(self, node: Node) -> list[Any]:
        # RST block citation: ``.. [LABEL] body text``.
        # Extract the label and body via simple string parsing on the raw text
        # (tree-sitter exposes the bracketed label and body as a flat string
        # rather than separate child nodes in the RST grammar).
        text = self.as_text(node).strip()
        if text.startswith(".. ["):
            rest = text[3:]  # "[LABEL] body..."
            try:
                close = rest.index("]")
                label = rest[1:close]
                body = " ".join(rest[close + 1 :].split()).strip()
                return [Citation(label=label, children=[Paragraph([Text(body)])])]
            except ValueError:
                pass
        return [Unimplemented("citation", text)]

    def visit_citation_reference(self, node: Node) -> list[Any]:
        # Inline citation reference, RST form ``[LABEL]_``.
        text = self.as_text(node).strip()
        if text.startswith("[") and text.endswith("]_"):
            label = text[1:-2]
        else:
            # Defensive fallback for grammar shapes we haven't seen.
            label = text.strip("[]_")
        return [CitationReference(label=label)]

    def visit_transition(self, node: Node) -> list[Any]:
        return [ThematicBreak()]

    def visit_reference(self, node: Node) -> list[Any]:
        """
        RST hyperlink references.

        Backticked form (``\\`Display <target>\\`_``): the grammar exposes
        ``name`` and optional ``uri`` children, plus a trailing ``_`` node
        carrying either ``\\`_`` (named) or ``\\`__`` (anonymous).

        Bare form (``name_`` / ``name__``): leaf node with no children — the
        trailing underscore stays in the value and is stripped at resolution
        time, since the same lexical shape is also a Python identifier such as
        ``np.bool_``.
        """
        if not node.children:
            return [InlineRole(self.as_text(node), None, None)]

        by_type = {c.type: c for c in node.children}
        name = by_type.get("name")
        uri = by_type.get("uri")
        if name is None:
            # Embedded-URI autolink form: `<https://example.com/>`_
            # No display name — use the URI itself as the name, matching
            # docutils' behavior of rendering the bare URI.
            if uri is not None:
                uri_text = self.as_text(uri).replace("\n", " ")
                return [InlineRole(f"{uri_text} <{uri_text}>", None, None)]
            full_text = self.as_text(node)
            self._warn(
                "Hyperlink reference %r missing 'name' child; "
                "child types: %r; emitting Unimplemented.",
                full_text,
                [c.type for c in node.children],
            )
            return [Unimplemented("reference", full_text)]

        name_text = self.as_text(name).replace("\n", " ")
        if uri is None:
            return [InlineRole(name_text, None, None)]

        # Preserve the existing ``text <target>`` encoding so replace_InlineRole
        # splits it back into display + target.
        uri_text = self.as_text(uri).replace("\n", " ")
        return [InlineRole(f"{name_text} <{uri_text}>", None, None)]

    def _text_fallback(self, node: Node, fmt: str, *args: Any) -> list[Any]:
        self._warn(fmt + "; rendering as plain text.", *args)
        return [Text(self.as_text(node))]

    def visit_interpreted_text(self, node: Node) -> list[Any]:
        inventory = None
        domain = None
        role_value = None

        if len(node.children) == 2:
            role, text = node.children
            if role.type != "role" or text.type != "interpreted_text":
                return self._text_fallback(
                    node,
                    "interpreted_text has unexpected child types %r",
                    [c.type for c in node.children],
                )
            role_value = self.as_text(role)
            if not (role_value.startswith(":") and role_value.endswith(":")):
                return self._text_fallback(node, "Malformed role markup %r", role_value)
            role_value = role_value[1:-1]
            # Sphinx intersphinx: `:external+<inv>:<domain>:<role>:` forces a
            # cross-project lookup in the named inventory. Strip that prefix
            # first, then fall through to the ordinary domain:role handling.
            # See https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html#explicit-intersphinx
            if role_value.startswith("external+") and ":" in role_value:
                head, _, role_value = role_value.partition(":")
                inventory = head[len("external+") :]
                assert inventory, role_value
            if ":" in role_value:
                # TODO: error for pandas.io.orc:read_orc
                domain, role_value = role_value.split(":", 1)

        elif len(node.children) == 1:
            [text] = node.children
            if text.type != "interpreted_text":
                return self._text_fallback(
                    node,
                    "interpreted_text single child has unexpected type %r",
                    text.type,
                )
        else:
            return self._text_fallback(
                node,
                "interpreted_text has %d children (expected 1 or 2)",
                len(node.children),
            )

        text_value = self.as_text(text)
        if not text_value.startswith("`"):
            return self._text_fallback(
                node,
                "interpreted_text value does not start with '`': %r",
                text_value,
            )

        # Heuristic: tree-sitter RST sometimes folds a trailing alphanumeric
        # suffix (e.g. the 's' in '`None`s') into the interpreted_text node
        # because the RST spec forbids alphanumeric chars immediately after a
        # closing backtick.  When this happens text_value ends with the suffix
        # character rather than '`', so we strip it before the end-quote check.
        trailing_suffix = ""
        if not text_value.endswith("`"):
            last_backtick = text_value.rfind("`")
            if last_backtick > 0:
                trailing_suffix = text_value[last_backtick + 1 :]
                text_value = text_value[: last_backtick + 1]
            else:
                # No closing backtick found beyond the opening one — truly
                # malformed node.  Use the content as-is rather than crashing.
                self._warn(
                    "interpreted_text node has no closing backtick: %r.",
                    text_value,
                )
                inner_value = text_value[1:].replace("\n", " ").replace("`", "'")
                return [
                    InlineRole(
                        inner_value, domain=domain, role=role_value, inventory=inventory
                    )
                ]

        inner_value = text_value[1:-1].replace("\n", " ")

        if trailing_suffix and trailing_suffix.isalpha():
            self._warn(
                "Interpreted text %r has alphanumeric suffix %r immediately "
                "after closing backtick. "
                "RST-correct form is `%s`\\ %s. "
                "Splitting into role+text as a best-effort fix.",
                inner_value,
                trailing_suffix,
                inner_value,
                trailing_suffix,
            )
            t = InlineRole(
                inner_value,
                domain=domain,
                role=role_value,
                inventory=inventory,
            )
            return [t, Text(trailing_suffix)]
            # Non-alpha trailing char — fall through to existing handling below.

        if "`" in inner_value:
            self._warn(
                "Improper backtick found in interpreted text. "
                "This is usually due to a missing/stray backtick, or "
                "missing escape (`\\`) on trailing character : %r",
                inner_value,
            )
            inner_value = inner_value.replace("`", "'")

        t = InlineRole(
            inner_value,
            domain=domain,
            role=role_value,
            inventory=inventory,
        )
        return [t]

    def visit_standalone_hyperlink(self, node: Node) -> list[Any]:
        return self.visit_text(node)

    def visit_text(self, node: Node) -> list[Any]:
        text = self.as_text(node)
        if text.startswith(":func:"):
            self._warn(
                "Text node unexpectedly starts with ':func:'; "
                "this may indicate a parsing issue with roles."
            )
        t = Text(text)
        return [t]

    def visit_whitespace(self, node: Node) -> list[Any]:
        """
        Here whitespace seem to mean both spaces and newline.

        I believe we need to remove the newline, but there is some questions as
        to whether we should replace them with just space, or suppress them if
        preceded by spaced.
        """
        content = self.as_text(node)
        # assert set(content) in ({" "}, {"\n"}), repr(content)
        t = Text(" " * len(content))
        return [t]

    def visit_literal(self, node: Node) -> list[Any]:
        text = self.as_text(node)[2:-2]
        assert "\n\n" not in text
        t = InlineCode(text.replace("\n", " "))
        return [t]

    def visit_literal_block(self, node: Node) -> list[Code]:
        datas = self.as_text(node)
        first_offset = node.start_point[1]
        datas = " " * first_offset + datas
        b = Code(dedent(datas))
        return [b]

    def visit_bullet_list(self, node: Node) -> list[Any]:
        items = []
        for list_item in node.children:
            assert list_item.type == "list_item"
            # An empty list item (just the bullet, no body) is legal RST —
            # ``list-table`` directives in particular use ``* -`` to leave a
            # cell blank. tree-sitter-rst gives us a single-child list_item in
            # that case; treat it as an empty ListItem rather than asserting.
            if len(list_item.children) == 1:
                items.append(ListItem(()))
                continue
            assert len(list_item.children) == 2, list_item.children
            _bullet, body = list_item.children
            items.append(ListItem(self.visit(body)))
        return [BulletList(ordered=False, start=1, children=items)]

    def visit_section(self, node: Node) -> list[Any]:
        if node.children[0].type == "adornment":
            assert node.children[1].type == "title"
            tc = node.children[1]
            assert node.children[2].type == "adornment"
            assert len(node.children) == 3

            pre_text = self.as_text(node.children[0])
            set_pre_a = set(pre_text)

            post_text = self.as_text(node.children[2])
            set_post_a = set(post_text)

            assert len(set_pre_a) == 1
            assert len(set_post_a) == 1

            pre_a = next(iter(set_pre_a))
            post_a = next(iter(set_post_a))

            assert pre_a == post_a

            assert len(pre_text) == len(post_text)

            assert len(pre_text) >= len(self.as_text(tc))
        else:
            assert node.children[0].type == "title"
            tc = node.children[0]
            assert node.children[1].type == "adornment"
            assert len(node.children) == 2
            pre_a = ""
            post_text = self.as_text(node.children[1])
            set_post_a = set(post_text)
            # this triggers sometime because tree sitter missparse a few things like.
            #
            # ```
            # blah blah reference and new line with parenthesis
            # (like a year here)
            # ```
            assert len(set_post_a) == 1
            post_a = next(iter(set_post_a))
            # TODO: fails with pandas.compat._constants
            assert len(post_text) >= len(self.as_text(tc)), self.as_text(tc)

        assert post_a in allowed_adorn

        if pre_a + post_a in self._section_levels:
            level = self._section_levels[pre_a + post_a]
        else:
            level = len(self._section_levels)
            self._section_levels[pre_a + post_a] = level

        # Visit the title node's inline children so that ``code``, :role:`x`,
        # `link`_ etc. survive in the IR instead of being flattened to text.
        # Section.title is the same inline vocabulary used inside a Paragraph.
        title_inline = compress_word(self.visit(tc.with_whitespace()))
        # Strip a trailing whitespace Text node, matching visit_paragraph.
        if title_inline and title_inline[-1] == Text(" "):
            title_inline.pop()
        return [Section([], tuple(title_inline), level=level)]

    def visit_block_quote(self, node: Node) -> list[Any]:
        return [Blockquote(self.visit(node))]

    def visit_paragraph(self, node: Node) -> list[Any]:
        sub = self.visit(node.with_whitespace())
        acc = []
        acc2 = []

        for item in sub:
            if isinstance(item, Code):
                acc2.append(item)
                continue
            acc.append(item)
        if acc and acc[-1] == Text(" "):
            acc.pop()
        assert len(acc2) < 2
        p = Paragraph(compress_word(acc))
        return [p, *acc2]

    def visit_line_block(self, node: Node) -> list[Any]:
        # TODO
        # e.g: numpy/doc/source/user/c-info.how-to-extend.rst
        self._warn("Skipping line_block node: %r", self.as_text(node))
        return []

    def visit_substitution_reference(self, node: Node) -> list[Any]:
        # TODO
        return [SubstitutionRef(self.as_text(node))]

    def visit_doctest_block(self, node: Node) -> list[Code]:
        # TODO
        return self.visit_literal_block(node)

    def visit_field(self, node: Node) -> list[Any]:
        return []

    def visit_field_list(self, node: Node) -> list[FieldList | Options]:
        acc: list[str] = []

        lens = {len(f.children) for f in node.children}
        if lens == {3}:
            # option list: each field item is [:, name, :] with no body
            for list_item in node.children:
                assert list_item.type == "field"
                col1, name, col2 = list_item.children
                assert self.as_text(col1) == ":", col1
                assert self.as_text(col2) == ":", col2
                acc.append(self.as_text(name))
            return [Options(acc)]
        acc2: list[FieldListItem] = []
        if lens == {4}:
            for list_item in node.children:
                assert list_item.type == "field"
                _, name, _, body = list_item.children
                a, b = compress_word(self.visit(name)), compress_word(self.visit(body))
                # [_.to_json()for _ in a]
                # [_.to_json() for _ in b]
                f = FieldListItem(a, b)
                acc2.append(f)
            return [FieldList(acc2)]

        raise ValueError("mixed len...")

    def visit_enumerated_list(self, node: Node) -> list[Any]:
        items = []
        for list_item in node.children:
            assert list_item.type == "list_item"
            if len(list_item.children) == 1:
                items.append(ListItem(()))
                continue
            _bullet, body = list_item.children
            items.append(ListItem(self.visit(body)))
        return [BulletList(ordered=True, start=1, children=items)]

    def visit_target(self, node: Node) -> list[Any]:
        # Internal anchor target: ``.. _label:``
        if len(node.children) == 2:
            pp, name = node.children
            if pp.type == ".." and name.type == "name":
                raw = self.as_text(name)
                # raw is "_labelname:" — strip leading _ and trailing :
                label = raw[1:-1]
                return [Target(label=label)]
        # External named hyperlink target: ``.. _label: http://...`` or
        # ``.. _`Display Name`: http://...``. Tree-sitter-rst gives three
        # children: ``..``, ``name`` (``_label:`` / ``_`label`:`` / ``__:``)
        # and ``link``.
        if len(node.children) == 3:
            pp, name, link = node.children
            if pp.type == ".." and name.type == "name" and link.type == "link":
                raw = self.as_text(name)
                # Strip leading underscore(s) and trailing colon, then strip
                # surrounding backticks for quoted labels.
                label = raw.lstrip("_").rstrip(":").strip("`")
                url = self.as_text(link).strip()
                return [Target(label=label, url=url)]
        return [Unimplemented("target", self.as_text(node))]

    def visit_attribution(self, node: Node) -> list[Any]:
        # TODO:
        self._warn("attribution not implemented")
        return [Unimplemented("attribution", self.as_text(node))]

    def visit_inline_target(self, node: Node) -> list[Any]:
        # TODO:
        self._warn("inline_target not implemented")
        return [Unimplemented("inline_target", self.as_text(node))]

    def visit_directive(self, node: Node) -> list[Any]:
        """
        Main entry point for directives.

        Parses directive arguments, options and content into a UnprocessedDirective
        object.

        Parameters
        ----------
        node: Node
            The directive to parse

        Returns
        -------
        directive: UnprocessedDirective


        Notes
        -----

        The way tree sitter works when parsing directive, we will get a sequence
        of nodes of various types, thus we must iterate over them and look at
        their types, which is efficient in term of spaces, but as convenient
        as term of API, thus will try to disambiguate the various case we
        encounter to form something a bit more coherent. We want to have structs
        which all have the same fields, and the fields potentially emtpy if
        absent.


        Note though that some of the directive do allow to now have any
        arguments, or option and allow the content to start just after the
        ``::`` marker, and we will need some spacial casing/ workaround for
        this.

        """
        # TODO:
        # maybe make it part of the type if a block directive (has, or not), a body

        is_substitution_definition = False

        if len(node.children) == 4:
            # This directive has a body
            kinds = [n.type for n in node.children]
            if tuple(kinds) == ("type", "::", " ", "body"):
                is_substitution_definition = True
                _role, _1, _2, body = node.children
            elif tuple(kinds) == ("..", "type", "::", "body"):
                _1, _role, _2, body = node.children
            else:
                raise AssertionError
            assert body.type == "body"
            assert _role.type == "type"
            body_children = body.children
            raw = self.as_text(body)
        elif len(node.children) == 3:
            # this rarely happens, but for example, we can find ``.. toctree::`` empty directive.
            _1, _role, _2 = node.children
            body_children = []
            raw = ""
        else:
            raise ValueError(f"Wrong number of children: {len(node.children)}")

        # Sphinx / docutils a bit more lenient
        if _role.end_point != _2.start_point and not is_substitution_definition:
            raise errors.SpaceAfterBlockDirectiveError(
                f"space present in {self.as_text(node)!r}"
            )

        role = self.as_text(_role)

        groups = itertools.groupby(body_children, lambda x: x.type)
        groups_list: list[tuple[Any, list[Any]]] = [(k, list(v)) for k, v in groups]
        for k, _ in groups_list:
            assert k in {"arguments", "content", "options"}, k

        if role == "warning":
            # The warning directive does not take a title argument;
            # however, the contents for the directive may be defined inline
            # with the directive name, or as a separate block.
            # See https://docutils.sourceforge.io/docs/ref/doctree.html#warning
            if len(groups_list) == 1:
                content_node = list(groups_list[0][1])
                content = self.as_text(content_node[0])
            elif len(groups_list) == 2:
                content_node = [groups_list[0][1][0], groups_list[1][1][0]]
                content = (
                    self.as_text(content_node[0]) + " " + self.as_text(content_node[1])
                )
            else:
                raise ValueError(f"{role} directive has no content")

            padding = (content_node[0].start_point[1] - _1.start_point[1]) * " "
            content = dedent(padding + content).lstrip(" ")
            argument = ""
            options: list[tuple[str, str]] = []
            groups_list = []
            children = []

        else:
            if groups_list and groups_list[0][0] == "arguments":
                arg = list(groups_list.pop(0)[1])
                assert len(arg) == 1
                argument = self.as_text(arg[0])
            else:
                argument = ""

            if groups_list and groups_list[0][0] == "options":
                # to parse
                p0 = groups_list.pop(0)
                options = []
                assert len(p0[1]) == 1
                opt_node = p0[1][0]
                for field in opt_node.children:
                    assert field.type == "field"
                    if len(field.children) == 4:
                        _c1, name, _c2, body = field.children
                        options.append((self.as_text(name), self.as_text(body)))
                    elif len(field.children) == 3:
                        _c1, name, _c2 = field.children
                        options.append((self.as_text(name), ""))
                    else:
                        raise AssertionError
            else:
                options = []

            if groups_list and groups_list[0][0] == "content":
                # to parse
                content_node = list(groups_list.pop(0)[1])
                assert len(content_node) == 1
                content = self.as_text(content_node[0])
                padding = (content_node[0].start_point[1] - _1.start_point[1]) * " "
                content = dedent(padding + content)
                children = self.visit(content_node[0])
            else:
                content = ""
                children = []

        assert not groups_list
        # todo , we may want to see about the indentation of the content.

        directive = UnprocessedDirective(
            role, argument, dict(options), content, children=children, raw=raw
        )
        return [directive]

    def visit_footnote_reference(self, node: Node) -> list[Any]:
        # Inline footnote reference, RST forms ``[1]_``, ``[#]_``,
        # ``[#name]_``, ``[*]_``.
        text = self.as_text(node).strip()
        if text.startswith("[") and text.endswith("]_"):
            label = text[1:-2]
        else:
            # Defensive fallback for grammar shapes we haven't seen.
            label = text.strip("[]_")
        return [FootnoteReference(label=label)]

    def visit_emphasis(self, node: Node) -> list[Any]:
        # TODO
        return [Emphasis([Text(self.as_text(node)[1:-1])])]

    def visit_substitution_definition(self, node: Node) -> list[Any]:
        assert len(node.children) == 3
        _dotdot, sub, directive = node.children
        assert self.as_text(_dotdot) == ".."
        assert sub.type == "substitution"
        assert directive.type == "directive"
        return [
            SubstitutionDef(
                value=self.as_text(sub),
                children=self.visit_directive(directive),
            )
        ]

    def visit_comment(self, node: Node) -> list[Any]:
        # Comments survive into the JSON IR so downstream tooling can
        # post-process them. They are stripped during CBOR pack — see
        # ``Node.cbor`` — and never appear in published bundles.
        return [Comment(self.as_text(node))]

    def visit_strong(self, node: Node) -> list[Any]:
        return [Strong([Text(self.as_text(node)[2:-2])])]

    def visit_footnote(self, node: Node) -> list[Any]:
        # RST block footnote: ``.. [LABEL] body text`` where LABEL is one of
        # a number (``1``), ``#`` (auto-numbered), ``#name`` (auto-numbered
        # named), or ``*`` (auto-symbol).
        #
        # The tree-sitter grammar exposes the label and body as named child
        # nodes (``label`` and ``body``); fall back to text parsing if the
        # shape is unexpected.
        by_type = {c.type: c for c in node.children}
        label_node = by_type.get("label")
        body_node = by_type.get("body")
        if label_node is not None:
            label_text = self.as_text(label_node).strip()
            if label_text.startswith("[") and label_text.endswith("]"):
                label = label_text[1:-1]
            else:
                label = label_text.strip("[]")
            if body_node is not None:
                children = self.visit(body_node)
                paragraphs = [c for c in children if isinstance(c, Paragraph)]
                if not paragraphs:
                    paragraphs = [Paragraph([])]
                return [Footnote(label=label, children=paragraphs)]
            return [Footnote(label=label, children=[Paragraph([])])]
        # Fallback: best-effort string parse of the raw text.
        text = self.as_text(node).strip()
        if text.startswith(".. ["):
            rest = text[3:]
            try:
                close = rest.index("]")
                label = rest[1:close]
                body = " ".join(rest[close + 1 :].split()).strip()
                return [Footnote(label=label, children=[Paragraph([Text(body)])])]
            except ValueError:
                pass
        return [Unimplemented("footnote", text)]

    def visit_escape_sequence(self, node: Node) -> list[Any]:
        # RST escape: backslash followed by the escaped character.
        # `\ ` (backslash-space) is a zero-width separator used to adjoin
        # inline markup to surrounding text (e.g. ``**word**\ s``); emit
        # nothing.  All other escapes: drop the backslash, emit the character.
        text = self.as_text(node)
        if text == "\\ ":
            return []
        return [Text(text[1:]) if len(text) > 1 else Text(text)]

    def _table_text(self, node: Node) -> str:
        # as_text() starts at start_byte, which is after the leading
        # indentation of the first line.  Re-add that whitespace so
        # dedent() can compute the correct common prefix across all lines.
        col = node.start_point[1]
        return dedent(" " * col + self.as_text(node))

    def visit_grid_table(self, node: Node) -> list[Any]:
        # Grid tables aren't yet parsed into structured Table rows; preserve
        # the verbatim RST source as a Code block until a real parser lands.
        return [Code(self._table_text(node))]

    def visit_simple_table(self, node: Node) -> list[Any]:
        # Simple tables aren't yet parsed into structured Table rows; preserve
        # the verbatim RST source as a Code block until a real parser lands.
        return [Code(self._table_text(node))]

    def visit_ERROR(self, node: Node) -> list[Any]:
        """
        Tree-sitter ERROR node: a run of tokens no grammar rule accepts.

        Keep the source text rather than deleting it, and queue a warning so
        the degradation is visible. Inside inline content (a paragraph, a
        term, ...) the text is spliced in as ``Text``; at block level it is
        wrapped in a ``Paragraph`` so the parent still holds block content.
        """
        text = self.as_text(node)
        if not text.strip():
            return []
        leading = text[: len(text) - len(text.lstrip())]
        line = node.start_point[0] + 1 + leading.count("\n")
        self._warn(
            "RST parse error at line %d, keeping source as plain text: %r",
            line,
            text if len(text) <= 80 else text[:77] + "...",
        )
        parent = node.node.parent
        if parent is not None and parent.type in _INLINE_PARENTS:
            return [Text(text)]
        return [Paragraph([Text(text.strip())])]

    def visit_definition_list(self, node: Node) -> list[Any]:
        acc = []
        for list_item in node.children:
            assert list_item.type == "list_item"
            if len(list_item.children) == 2:
                term, definition = list_item.children
                assert term.type == "term"
                assert definition.type == "definition"
                _dd = self.visit(definition)
                acc.append(
                    DefListItem(
                        dt=self.visit_paragraph(term)[0],
                        dd=_dd,
                    )
                )
            elif len(list_item.children) == 4:
                term, _, classsifier, definition = list_item.children
                assert term.type == "term"
                assert definition.type == "definition"
                assert classsifier.type == "classifier"
                assert _.type == ":"
                _dd = self.visit(definition)
                # TODO missing type (the classifier is currently dropped).
                acc.append(
                    DefListItem(
                        dt=Paragraph(compress_word(self.visit(term))),
                        dd=_dd,
                    )
                )
            else:
                # TODO
                return []

        return [DefList(acc)]


def nest_sections(items: list[Any]) -> list[Section]:
    if not items:
        return []
    acc = []
    if not isinstance(items[0], Section):
        acc.append(Section([], ()))
    for item in items:
        if isinstance(item, Section):
            acc.append(item)
        else:
            acc[-1].children = (*acc[-1].children, item)
    return acc


def _find_error_nodes(node: Any) -> list[Any]:
    """Return all ERROR nodes in the tree via depth-first walk."""
    results = []
    if node.is_error:
        results.append(node)
    elif node.has_error:
        for child in node.children:
            results.extend(_find_error_nodes(child))
    return results


def _byte_offset_to_line(text: bytes, byte_offset: int) -> int:
    """Convert a byte offset into a 1-based line number in `text`."""
    return text.count(b"\n", 0, max(0, byte_offset)) + 1


def _visitor_failure_byte(exc: BaseException) -> int | None:
    """Innermost byte offset from a visitor frame's `node` local, if any."""
    tb = exc.__traceback__
    byte: int | None = None
    while tb is not None:
        node = tb.tb_frame.f_locals.get("node")
        start_byte = getattr(node, "start_byte", None)
        if isinstance(start_byte, int):
            byte = start_byte
        tb = tb.tb_next
    return byte


def _iter_footnote_nodes(nodes: Any) -> Iterator[Footnote | FootnoteReference]:
    """Yield Footnote and FootnoteReference instances in document order.

    Walks anything exposing a ``children`` attribute; also descends into
    ``Section.title`` so references inside section titles get rewritten.
    """
    for n in nodes:
        if isinstance(n, (Footnote, FootnoteReference)):
            yield n
        title = getattr(n, "title", None)
        if title:
            yield from _iter_footnote_nodes(title)
        children = getattr(n, "children", None)
        if children and isinstance(n, _IRNode):
            yield from _iter_footnote_nodes(children)


def _auto_number_footnotes(sections: list[Section]) -> None:
    """Resolve ``#`` and ``#name`` footnote labels to concrete numbers.

    RST allows three kinds of label: explicit (``1``), auto-numbered
    anonymous (``#``), and auto-numbered named (``#name``). The
    anonymous form is ambiguous on its own — the renderer keys anchors
    on the label, so multiple ``#`` footnotes would collide. Resolve to
    sequential integers (skipping any explicitly-used numbers) so each
    definition gets a unique anchor and each reference points at the
    matching definition.
    """
    all_fn = list(_iter_footnote_nodes(sections))
    used: set[int] = set()
    for n in all_fn:
        if isinstance(n, Footnote) and n.label.isdigit():
            used.add(int(n.label))

    counter = itertools.count(1)

    def next_number() -> str:
        for i in counter:
            if i not in used:
                used.add(i)
                return str(i)
        raise AssertionError("unreachable")

    anon_queue: list[str] = []
    name_map: dict[str, str] = {}
    for n in all_fn:
        if not isinstance(n, Footnote):
            continue
        label = n.label
        if label == "#":
            new = next_number()
            n.label = new
            anon_queue.append(new)
        elif label.startswith("#") and len(label) > 1:
            name = label[1:]
            if name not in name_map:
                name_map[name] = next_number()
            n.label = name_map[name]

    anon_iter = iter(anon_queue)
    for n in all_fn:
        if not isinstance(n, FootnoteReference):
            continue
        label = n.label
        if label == "#":
            n.label = next(anon_iter, label)
        elif label.startswith("#") and len(label) > 1:
            name = label[1:]
            if name in name_map:
                n.label = name_map[name]


@functools.lru_cache(maxsize=512)
def _parse_cached(text: bytes) -> tuple[tuple[Section, ...], tuple[str, ...]]:
    """
    Cached inner function: parse RST text into nested, auto-numbered sections
    plus the warnings the visitor queued.

    Only depends on the text. The returned sections are a shared template:
    never hand them out directly, :func:`parse` deep-copies them first.
    """
    tree = parser.parse(text)
    root = Node(tree.root_node)
    visitor = TSVisitor(text)
    try:
        res = visitor.visit_document(root)
    except errors.SpaceAfterBlockDirectiveError:
        raise
    except Exception as e:
        byte = _visitor_failure_byte(e)
        if byte is None:
            errs = _find_error_nodes(tree.root_node)
            if errs:
                byte = errs[0].start_byte
        line = _byte_offset_to_line(text, byte) if byte is not None else 1
        raise TreeSitterParseError(str(e), line=line) from e
    ns = nest_sections(res)
    _auto_number_footnotes(ns)
    return tuple(ns), tuple(visitor.warnings)


def parse(
    text: bytes,
    qa: str | None = None,
    *,
    warn: Callable[[str], object] | None = None,
) -> list[Section]:
    """
    Parse RST ``text`` into a list of nested :class:`Section` nodes.

    Parsing is cached on ``text``, but every call gets its own copy of the
    tree: downstream visitors (``TreeReplacer``, include resolution) mutate
    nodes in place, and two documents with identical source must not see
    each other's edits.

    Warnings queued during parsing are re-emitted on every call, cache hit
    or miss, labelled with ``qa``. Pass ``warn`` to route them (e.g. to
    gen's ``Diagnostics``) instead of the module logger.
    """
    sections, warnings = _parse_cached(text)
    for message in warnings:
        if warn is not None:
            warn(message)
        else:
            log.warning("%s in (%s)", message, qa or "<rst>")
    return copy.deepcopy(list(sections))


class TreeSitterParseError(Exception):
    def __init__(self, message: str = "", *, line: int = 1):
        super().__init__(message)
        self.line = line
