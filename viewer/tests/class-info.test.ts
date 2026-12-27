import { describe, it, expect } from "vitest";
import { classInfoRows } from "../src/docs/lib/class-info.ts";
import type { ClassInfoT, IRNode } from "../src/shared/lib/ir-reader.ts";

const xref = (value: string) => ({ __type: "CrossRef", value }) as unknown as IRNode;
const code = (value: string) => ({ __type: "InlineCode", value }) as unknown as IRNode;
const info = (bases: IRNode[], metaclass: IRNode | null): ClassInfoT => ({
  __type: "ClassInfo",
  __tag: 4073,
  bases,
  metaclass,
});

describe("classInfoRows", () => {
  it("links resolvable classes and names the rest, in declaration order", () => {
    const resolve = (n: unknown) =>
      (n as { value: string }).value === "pkg.a:A" ? { url: "/a/", label: "pkg.a:A" } : null;
    const rows = classInfoRows(
      info([code("pkg._p:_P"), xref("pkg.a:A")], xref("abc:ABCMeta")),
      resolve
    );
    expect(rows).toEqual([
      {
        title: "Bases",
        classes: [
          { qualname: "pkg._p:_P", label: "_P", url: null, external: false },
          { qualname: "pkg.a:A", label: "A", url: "/a/", external: false },
        ],
      },
      {
        title: "Metaclass",
        classes: [{ qualname: "abc:ABCMeta", label: "ABCMeta", url: null, external: false }],
      },
    ]);
  });

  it("has no rows for a plain class", () => {
    expect(classInfoRows(info([], null), () => null)).toEqual([]);
  });
});
