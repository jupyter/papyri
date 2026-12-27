import { describe, it, expect } from "vitest";
import { qualnameParts } from "../src/shared/lib/qualname.ts";

describe("qualnameParts", () => {
  it("cuts after each separator and loses nothing", () => {
    const parts = qualnameParts("pkg.sub:Cls.method");
    expect(parts).toEqual(["pkg.", "sub:", "Cls.", "method"]);
    expect(parts.join("")).toBe("pkg.sub:Cls.method");
  });
  it("leaves a bare name whole", () => {
    expect(qualnameParts("numpy")).toEqual(["numpy"]);
  });
});
