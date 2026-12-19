// Versions of one project on /projects/<pkg>, newest first, with per-version
// list/unlist and delete. Shows metadata only: the admin host never renders
// bundle content, so each version links out to the docs host instead.
import { useState } from "react";

export interface ProjectVersion {
  ver: string;
  ingested: boolean;
  archived: boolean;
  sizeBytes: number | null;
  /** Unix epoch seconds. */
  ingestedAt: number | null;
  /** Unlisted by a maintainer: renders by direct URL, never listed or "latest". */
  unlisted: boolean;
  latest: boolean;
  /** Bundle landing page on the docs host. */
  href: string;
  /** Ingest report on the admin host. */
  reportHref: string;
}

interface Props {
  project: string;
  initial: ProjectVersion[];
}

function formatSize(bytes: number | null): string {
  if (bytes === null) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

function formatDate(epoch: number | null): string {
  if (epoch === null) return "—";
  return new Date(epoch * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

export default function ProjectVersionsPanel({ project, initial }: Props) {
  const [rows, setRows] = useState(initial);
  const [busy, setBusy] = useState<string | null>(null);
  const [result, setResult] = useState<{ ok: boolean; msg: string } | null>(null);

  const onToggleListed = async (v: ProjectVersion) => {
    const unlist = !v.unlisted;
    if (
      unlist &&
      !window.confirm(
        `Unlist ${project} ${v.ver}? It disappears from listings and is never "latest"; ` +
          "its pages stay reachable by direct URL, with a banner. You can list it again later."
      )
    )
      return;
    setBusy(v.ver);
    setResult(null);
    try {
      const params = new URLSearchParams({
        pkg: project,
        ver: v.ver,
        visibility: unlist ? "unlisted" : "listed",
      });
      const resp = await fetch(`/api/bundle-visibility?${params}`, { method: "POST" });
      const body = (await resp.json()) as { ok: boolean; error?: string };
      if (!resp.ok || !body.ok) {
        setResult({ ok: false, msg: `Error: ${body.error ?? `HTTP ${resp.status}`}` });
      } else {
        setResult({
          ok: true,
          msg: `${unlist ? "Unlisted" : "Listed"} ${project} ${v.ver}. Reload to see which version is now "latest".`,
        });
        setRows((rs) =>
          rs.map((r) =>
            r.ver === v.ver ? { ...r, unlisted: unlist, latest: unlist ? false : r.latest } : r
          )
        );
      }
    } catch (err) {
      setResult({ ok: false, msg: `Network error: ${err}` });
    }
    setBusy(null);
  };

  const onDelete = async (v: ProjectVersion) => {
    if (
      !window.confirm(
        `Delete ${project} ${v.ver}? Its pages and raw archive are removed for good; ` +
          "upload it again to bring it back."
      )
    )
      return;
    setBusy(v.ver);
    setResult(null);
    try {
      // raw=1: a maintainer's delete is final, otherwise a reingest restores it.
      const params = new URLSearchParams({ pkg: project, ver: v.ver, raw: "1" });
      const resp = await fetch(`/api/delete-bundle?${params}`, { method: "POST" });
      const body = (await resp.json()) as { ok: boolean; error?: string };
      if (!resp.ok || !body.ok) {
        setResult({ ok: false, msg: `Error: ${body.error ?? `HTTP ${resp.status}`}` });
      } else {
        setResult({ ok: true, msg: `Deleted ${project} ${v.ver}.` });
        setRows((rs) => rs.filter((r) => r.ver !== v.ver));
      }
    } catch (err) {
      setResult({ ok: false, msg: `Network error: ${err}` });
    }
    setBusy(null);
  };

  return (
    <div className="console-versions">
      {rows.length === 0 ? (
        <p className="console-muted">No versions on the server.</p>
      ) : (
        <div className="console-table-wrap">
          <table className="console-table">
            <thead>
              <tr>
                <th scope="col">Version</th>
                <th scope="col">Status</th>
                <th scope="col">Uploaded</th>
                <th scope="col" className="console-num">
                  Size
                </th>
                <th scope="col" colSpan={4}>
                  <span className="console-sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((v) => (
                <tr key={v.ver}>
                  <th scope="row">
                    <code className="console-version">{v.ver}</code>
                  </th>
                  <td>
                    <span className="console-badges">
                      {v.latest && <span className="console-badge console-badge--ok">latest</span>}
                      {!v.ingested ? (
                        <span
                          className="console-badge"
                          title="In the raw archive but not ingested; a reingest restores it"
                        >
                          archived only
                        </span>
                      ) : v.unlisted ? (
                        <span
                          className="console-badge console-badge--warn"
                          title="Reachable by direct URL only"
                        >
                          unlisted
                        </span>
                      ) : (
                        <span className="console-badge console-badge--info">listed</span>
                      )}
                    </span>
                  </td>
                  <td className="console-nowrap">{formatDate(v.ingestedAt)}</td>
                  <td className="console-num console-nowrap">{formatSize(v.sizeBytes)}</td>
                  <td className="console-action-cell">
                    {v.ingested && (
                      <a
                        className="console-btn console-btn--small"
                        href={v.href}
                        aria-label={`View ${project} ${v.ver} docs on the docs site`}
                      >
                        Docs&nbsp;↗
                      </a>
                    )}
                  </td>
                  <td className="console-action-cell">
                    {v.ingested && (
                      <a
                        className="console-btn console-btn--small"
                        href={v.reportHref}
                        aria-label={`Ingest report for ${project} ${v.ver}`}
                      >
                        Report
                      </a>
                    )}
                  </td>
                  <td className="console-action-cell">
                    {v.archived && (
                      <button
                        type="button"
                        className="console-btn console-btn--small"
                        disabled={busy !== null}
                        onClick={() => onToggleListed(v)}
                        aria-label={`${v.unlisted ? "List" : "Unlist"} ${project} ${v.ver}`}
                      >
                        {v.unlisted ? "List" : "Unlist"}
                      </button>
                    )}
                  </td>
                  <td className="console-action-cell">
                    <button
                      type="button"
                      className="console-btn console-btn--small console-btn--danger"
                      disabled={busy !== null}
                      onClick={() => onDelete(v)}
                      aria-label={`Delete ${project} ${v.ver}`}
                    >
                      {busy === v.ver ? "Working…" : "Delete"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div role="status" aria-live="polite">
        {result && (
          <p
            className={`console-notice ${result.ok ? "console-notice--ok" : "console-notice--error"}`}
          >
            {result.msg}
          </p>
        )}
      </div>
    </div>
  );
}
