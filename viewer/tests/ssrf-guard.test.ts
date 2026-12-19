import { describe, it, expect } from "vitest";
import { isSafeUrl, safeFetch, UnsafeUrlError, MAX_REDIRECTS } from "../src/console/lib/safe-fetch.ts";

describe("isSafeUrl SSRF guard", () => {
  it("allows external URLs (https://docs.scipy.org/objects.inv)", () => {
    expect(isSafeUrl("https://docs.scipy.org/objects.inv")).toBe(true);
  });

  it("rejects localhost", () => {
    expect(isSafeUrl("http://localhost/objects.inv")).toBe(false);
  });

  it("rejects loopback (127.0.0.1)", () => {
    expect(isSafeUrl("http://127.0.0.1/objects.inv")).toBe(false);
  });

  it("rejects cloud metadata (169.254.169.254)", () => {
    expect(isSafeUrl("http://169.254.169.254/latest/meta-data/")).toBe(false);
  });

  it("rejects private range (192.168.1.1)", () => {
    expect(isSafeUrl("http://192.168.1.1/objects.inv")).toBe(false);
  });

  it("rejects IPv6 loopback (::1)", () => {
    expect(isSafeUrl("http://[::1]/objects.inv")).toBe(false);
  });

  it("rejects private range (10.0.0.1)", () => {
    expect(isSafeUrl("http://10.0.0.1/objects.inv")).toBe(false);
  });

  it("rejects non-http(s) protocols (ftp://)", () => {
    expect(isSafeUrl("ftp://example.com/objects.inv")).toBe(false);
  });

  it("rejects private range 172.16.0.0/12", () => {
    expect(isSafeUrl("http://172.16.0.1/objects.inv")).toBe(false);
    expect(isSafeUrl("http://172.31.255.1/objects.inv")).toBe(false);
  });

  it("rejects IPv6 ULA (fc00::)", () => {
    expect(isSafeUrl("http://[fc00::1]/objects.inv")).toBe(false);
  });

  it("rejects IPv6 ULA (fd00::)", () => {
    expect(isSafeUrl("http://[fd00::1]/objects.inv")).toBe(false);
  });

  it("rejects IPv6 link-local (fe80::)", () => {
    expect(isSafeUrl("http://[fe80::1]/objects.inv")).toBe(false);
  });

  it("rejects 0.0.0.0", () => {
    expect(isSafeUrl("http://0.0.0.0/objects.inv")).toBe(false);
  });

  it("allows 172.15.0.0 (outside private range)", () => {
    expect(isSafeUrl("http://172.15.0.1/objects.inv")).toBe(true);
  });

  it("allows 172.32.0.0 (outside private range)", () => {
    expect(isSafeUrl("http://172.32.0.1/objects.inv")).toBe(true);
  });

  it("rejects malformed URLs", () => {
    expect(isSafeUrl("not a url")).toBe(false);
  });

  it("rejects localhost with different cases", () => {
    expect(isSafeUrl("http://LOCALHOST/objects.inv")).toBe(false);
    expect(isSafeUrl("http://LocalHost/objects.inv")).toBe(false);
  });
});

describe("isSafeUrl: alternate spellings of internal addresses", () => {
  it.each([
    "http://[::ffff:169.254.169.254]/", // IPv4-mapped IPv6, canonicalised to [::ffff:a9fe:a9fe]
    "http://[::ffff:127.0.0.1]/",
    "http://[::ffff:10.0.0.1]/",
    "http://[::]/",
    "http://[0:0:0:0:0:0:0:1]/",
    "http://[febf::1]/", // top of fe80::/10
    "http://0x7f.1/", // hex/short IPv4 → 127.0.0.1
    "http://2130706433/", // decimal IPv4 → 127.0.0.1
    "http://0.1.2.3/",
    "http://100.64.0.1/", // carrier-grade NAT
    "http://localhost./",
    "http://metadata.localhost/",
  ])("rejects %s", (url) => {
    expect(isSafeUrl(url)).toBe(false);
  });

  it.each(["http://[::ffff:8.8.8.8]/", "http://[2606:4700::1111]/", "http://100.128.0.1/"])(
    "allows %s",
    (url) => {
      expect(isSafeUrl(url)).toBe(true);
    }
  );
});

/** Fake fetch serving a fixed map of URL → response, recording calls. */
function fakeFetch(routes: Record<string, () => Response>) {
  const calls: Array<{ url: string; redirect: RequestRedirect | undefined }> = [];
  const impl = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, redirect: init?.redirect });
    const route = routes[url];
    if (!route) throw new Error(`unexpected fetch ${url}`);
    return route();
  }) as typeof fetch;
  return { impl, calls };
}

const redirect =
  (to: string, status = 302) =>
  () =>
    new Response(null, { status, headers: { Location: to } });
const ok = (body: string) => () => new Response(body, { status: 200 });

describe("safeFetch", () => {
  it("fetches a safe URL with redirects disabled at the fetch layer", async () => {
    const { impl, calls } = fakeFetch({ "https://docs.example.org/objects.inv": ok("inv") });
    const res = await safeFetch("https://docs.example.org/objects.inv", {}, impl);
    expect(await res.text()).toBe("inv");
    expect(calls).toEqual([{ url: "https://docs.example.org/objects.inv", redirect: "manual" }]);
  });

  it("rejects an unsafe initial URL without fetching", async () => {
    const { impl, calls } = fakeFetch({});
    await expect(safeFetch("http://169.254.169.254/latest", {}, impl)).rejects.toBeInstanceOf(
      UnsafeUrlError
    );
    expect(calls).toHaveLength(0);
  });

  it("follows a redirect to another public host", async () => {
    const { impl, calls } = fakeFetch({
      "https://a.example.org/objects.inv": redirect("https://b.example.org/objects.inv", 301),
      "https://b.example.org/objects.inv": ok("inv"),
    });
    const res = await safeFetch("https://a.example.org/objects.inv", {}, impl);
    expect(await res.text()).toBe("inv");
    expect(calls.map((c) => c.url)).toEqual([
      "https://a.example.org/objects.inv",
      "https://b.example.org/objects.inv",
    ]);
  });

  it("resolves relative Location headers against the current URL", async () => {
    const { impl } = fakeFetch({
      "https://a.example.org/doc/objects.inv": redirect("../stable/objects.inv"),
      "https://a.example.org/stable/objects.inv": ok("inv"),
    });
    const res = await safeFetch("https://a.example.org/doc/objects.inv", {}, impl);
    expect(await res.text()).toBe("inv");
  });

  it.each([
    "http://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1:4321/api/users",
    "http://[::ffff:a9fe:a9fe]/",
    "http://localhost/",
  ])("refuses a redirect to %s without fetching it", async (target) => {
    const { impl, calls } = fakeFetch({ "https://evil.example.org/objects.inv": redirect(target) });
    await expect(safeFetch("https://evil.example.org/objects.inv", {}, impl)).rejects.toThrow(
      /redirect to a private or reserved address/
    );
    expect(calls).toHaveLength(1);
  });

  it("re-checks every hop, not just the first redirect", async () => {
    const { impl, calls } = fakeFetch({
      "https://a.example.org/": redirect("https://b.example.org/"),
      "https://b.example.org/": redirect("http://10.0.0.5/"),
    });
    await expect(safeFetch("https://a.example.org/", {}, impl)).rejects.toBeInstanceOf(
      UnsafeUrlError
    );
    expect(calls).toHaveLength(2);
  });

  it("gives up after MAX_REDIRECTS hops", async () => {
    const { impl, calls } = fakeFetch({ "https://loop.example.org/": redirect("/") });
    await expect(safeFetch("https://loop.example.org/", {}, impl)).rejects.toThrow(
      /too many redirects/
    );
    expect(calls).toHaveLength(MAX_REDIRECTS + 1);
  });

  it("returns a 3xx without Location as-is", async () => {
    const { impl } = fakeFetch({
      "https://a.example.org/": () => new Response(null, { status: 300 }),
    });
    expect((await safeFetch("https://a.example.org/", {}, impl)).status).toBe(300);
  });
});
