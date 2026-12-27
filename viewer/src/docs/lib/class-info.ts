// View-model for ClassInfo.astro: the bases and metaclass of a class page.
import type { ClassInfoT, IRNode } from "../../shared/lib/ir-reader.ts";
import type { XRefResolver } from "./xref.ts";

export interface ClassLink {
  /** Fully qualified name, `module:qualname`. */
  qualname: string;
  /** The part of `qualname` after the module. */
  label: string;
  /** Null when the class has no page to link to. */
  url: string | null;
  external: boolean;
}

export interface ClassInfoRow {
  title: string;
  classes: ClassLink[];
}

export function classInfoRows(info: ClassInfoT, resolveXref: XRefResolver): ClassInfoRow[] {
  // `node` is a CrossRef or an InlineCode; both carry the name in `value`.
  const link = (node: IRNode): ClassLink => {
    const qualname = String((node as { value?: unknown }).value ?? "");
    const target = node.__type === "CrossRef" ? resolveXref(node) : null;
    return {
      qualname,
      label: qualname.slice(qualname.indexOf(":") + 1),
      url: target?.url ?? null,
      external: target?.external ?? false,
    };
  };
  const rows: ClassInfoRow[] = [];
  if (info.bases.length > 0) rows.push({ title: "Bases", classes: info.bases.map(link) });
  if (info.metaclass) rows.push({ title: "Metaclass", classes: [link(info.metaclass)] });
  return rows;
}
