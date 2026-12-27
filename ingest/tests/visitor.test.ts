/**
 * Tests for visitor.ts: collectForwardRefs and collectForwardRefsFromSection.
 */

import { describe, it, expect } from "vitest";
import { collectForwardRefs, collectForwardRefsFromSection } from "../src/visitor.ts";
import type { TypedNode } from "../src/encoder.ts";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function refInfo(module: string, version: string, kind: string, path: string): TypedNode {
  return { __type: "RefInfo", __tag: 4000, module, version, kind, path };
}

function localRef(kind: string, path: string): TypedNode {
  return { __type: "RefInfo", __tag: 4000, module: "mymod", version: "1.0", kind, path };
}

function section(children: unknown[] = [], title: string | null = null): TypedNode {
  return { __type: "Section", __tag: 4015, children, title, level: 1, target: null };
}

function paragraph(children: unknown[] = []): TypedNode {
  return { __type: "Paragraph", __tag: 4045, children };
}

function figure(module: string, version: string, path: string): TypedNode {
  return {
    __type: "Figure",
    __tag: 4024,
    value: refInfo(module, version, "assets", path),
  };
}

function ingestedDoc(overrides: Partial<TypedNode> = {}): TypedNode {
  return {
    __type: "IngestedDoc",
    __tag: 4010,
    _content: {},
    _ordered_sections: [],
    item_file: null,
    item_line: null,
    item_type: null,
    aliases: [],
    example_section_data: null,
    see_also: [],
    signature: null,
    references: null,
    qa: "test.func",
    arbitrary: [],
    local_refs: [],
    class_info: null,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// collectForwardRefs
// ---------------------------------------------------------------------------

describe("collectForwardRefs", () => {
  it("returns empty list for a doc with no refs", () => {
    const doc = ingestedDoc();
    expect(collectForwardRefs(doc)).toEqual([]);
  });

  it("collects RefInfo nodes from _content sections", () => {
    const ref = refInfo("numpy", "2.0", "module", "numpy.linspace");
    const doc = ingestedDoc({
      _content: { Summary: section([paragraph([ref])]) },
      _ordered_sections: ["Summary"],
    });
    const refs = collectForwardRefs(doc);
    expect(refs).toHaveLength(1);
    expect(refs[0]).toMatchObject({
      module: "numpy",
      version: "2.0",
      kind: "module",
      path: "numpy.linspace",
    });
  });

  it("skips RefInfo nodes with kind='local'", () => {
    const ref = localRef("local", "somesection");
    const doc = ingestedDoc({
      _content: { Summary: section([paragraph([ref])]) },
    });
    expect(collectForwardRefs(doc)).toEqual([]);
  });

  it("collects RefInfo nodes from example_section_data", () => {
    const ref = refInfo("scipy", "1.0", "module", "scipy.linalg");
    const doc = ingestedDoc({
      example_section_data: section([paragraph([ref])]),
    });
    const refs = collectForwardRefs(doc);
    expect(refs).toHaveLength(1);
    expect(refs[0]!.module).toBe("scipy");
  });

  it("collects RefInfo nodes from arbitrary sections", () => {
    const ref = refInfo("sklearn", "1.0", "module", "sklearn.linear_model");
    const doc = ingestedDoc({ arbitrary: [section([paragraph([ref])])] });
    const refs = collectForwardRefs(doc);
    expect(refs).toHaveLength(1);
    expect(refs[0]!.module).toBe("sklearn");
  });

  it("collects Figure refs from _content", () => {
    const fig = figure("numpy", "2.0", "fig_scatter.png");
    const doc = ingestedDoc({
      _content: { Notes: section([fig]) },
    });
    const refs = collectForwardRefs(doc);
    expect(refs).toHaveLength(1);
    expect(refs[0]).toMatchObject({ kind: "assets", path: "fig_scatter.png" });
  });

  it("collects the bases and metaclass of a class", () => {
    const xref = (r: TypedNode): TypedNode => ({
      __type: "CrossRef",
      __tag: 4002,
      value: r.path,
      reference: r,
      kind: "module",
    });
    const doc = ingestedDoc({
      class_info: {
        __type: "ClassInfo",
        __tag: 4073,
        bases: [xref(refInfo("traitlets", "?", "module", "traitlets:HasTraits"))],
        metaclass: xref(refInfo("abc", "?", "module", "abc:ABCMeta")),
      },
    });
    expect(collectForwardRefs(doc).map((r) => r.path)).toEqual([
      "abc:ABCMeta",
      "traitlets:HasTraits",
    ]);
  });

  it("deduplicates identical refs", () => {
    const ref = refInfo("numpy", "2.0", "module", "numpy.array");
    const doc = ingestedDoc({
      _content: {
        Summary: section([paragraph([ref])]),
        Notes: section([paragraph([ref])]),
      },
    });
    expect(collectForwardRefs(doc)).toHaveLength(1);
  });

  it("returns refs sorted lexicographically", () => {
    const r1 = refInfo("numpy", "2.0", "module", "numpy.zeros");
    const r2 = refInfo("numpy", "2.0", "module", "numpy.arange");
    const doc = ingestedDoc({
      _content: { Notes: section([paragraph([r1, r2])]) },
    });
    const refs = collectForwardRefs(doc);
    expect(refs.map((r) => r.path)).toEqual(["numpy.arange", "numpy.zeros"]);
  });

  it("ignores RefInfo nodes outside the walked subtrees", () => {
    // collectForwardRefs only walks _content / example_section_data /
    // arbitrary / see_also. A ref planted in any other field (here a
    // signature-shaped subtree) must not become a forward-ref edge, so
    // signature type references stay out of the graph.
    const ref = refInfo("numpy", "2.0", "module", "numpy.ndarray");
    const doc = ingestedDoc({
      signature: { __type: "SignatureNode", __tag: 4030, parameters: [ref] },
    });
    expect(collectForwardRefs(doc)).toEqual([]);
  });

  it("collects cross-package refs in canonical form (kind=module, version=?)", () => {
    // Since the sentinel unification, gen.py emits RefInfo(kind="module",
    // version="?") directly for cross-package refs — the visitor no longer
    // normalises the old (kind="api", version="*") form; any bundle still in
    // that form must be re-ingested from the raw archive.
    const ref = refInfo("numpy", "?", "module", "numpy.linspace");
    const doc = ingestedDoc({
      _content: { Summary: section([paragraph([ref])]) },
    });
    const refs = collectForwardRefs(doc);
    expect(refs).toHaveLength(1);
    expect(refs[0]).toMatchObject({
      module: "numpy",
      version: "?",
      kind: "module",
      path: "numpy.linspace",
    });
  });

  it("collects canonical refs nested inside CrossRef.reference", () => {
    const canonRef = refInfo("numpy", "?", "module", "numpy.linspace");
    const crossRef: TypedNode = {
      __type: "CrossRef",
      __tag: 4002,
      value: "linspace",
      reference: canonRef,
      kind: "module",
      anchor: null,
    };
    const doc = ingestedDoc({
      _content: { Summary: section([paragraph([crossRef])]) },
    });
    const refs = collectForwardRefs(doc);
    expect(refs).toHaveLength(1);
    expect(refs[0]).toMatchObject({
      module: "numpy",
      version: "?",
      kind: "module",
      path: "numpy.linspace",
    });
  });

  it("skips LocalRef-bearing CrossRefs (intra-bundle targets are not edges)", () => {
    // GenVisitor._ref_to_crossref in papyri/tree.py rewrites intra-bundle
    // CrossRef.reference from RefInfo to LocalRef so the bundle digest
    // doesn't depend on the bundle's own version. Both Python's
    // `IngestedDoc.all_forward_refs` and our `collectForwardRefs` then
    // walk only RefInfo nodes — so intra-bundle CrossRefs currently
    // produce no forward-ref edge, and back-ref queries against the
    // target are empty. Tracked under "Walk LocalRefs when building
    // the forward-ref graph" in `TODO`; once that lands this test
    // becomes the expected-shape assertion for the LocalRef path.
    const localRef: TypedNode = {
      __type: "LocalRef",
      __tag: 4022,
      kind: "module",
      path: "papyri.examples:example1",
    };
    const crossRef: TypedNode = {
      __type: "CrossRef",
      __tag: 4002,
      value: "example1",
      reference: localRef,
      kind: "module",
      anchor: null,
    };
    const doc = ingestedDoc({
      arbitrary: [section([paragraph([crossRef])])],
      qa: "papyri.examples",
    });
    expect(collectForwardRefs(doc)).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// collectForwardRefsFromSection
// ---------------------------------------------------------------------------

describe("collectForwardRefsFromSection", () => {
  it("returns empty list for a section with no refs", () => {
    expect(collectForwardRefsFromSection(section())).toEqual([]);
  });

  it("collects RefInfo nodes nested inside a section", () => {
    const ref = refInfo("numpy", "2.0", "module", "numpy.linspace");
    const sec = section([paragraph([ref])]);
    const refs = collectForwardRefsFromSection(sec);
    expect(refs).toHaveLength(1);
    expect(refs[0]!.path).toBe("numpy.linspace");
  });

  it("skips local refs", () => {
    const ref = localRef("local", "target");
    const sec = section([paragraph([ref])]);
    expect(collectForwardRefsFromSection(sec)).toEqual([]);
  });

  it("collects Figure asset refs nested in a section", () => {
    // Regression: example sections embed Figures, and their asset refs must
    // become graph edges (this function previously gathered Figure nodes but
    // had no branch to emit them, silently dropping the edges).
    const sec = section([figure("numpy", "2.0", "fig_example.png")]);
    const refs = collectForwardRefsFromSection(sec);
    expect(refs).toHaveLength(1);
    expect(refs[0]).toMatchObject({
      module: "numpy",
      kind: "assets",
      path: "fig_example.png",
    });
  });
});
