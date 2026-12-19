// Versions of one project on /my-projects, with a per-version delete.
// Shows metadata only: the admin host never renders bundle content, so each
// version links out to the docs host instead.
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
}

interface Props {
  project: string;
  initial: ProjectVersion[];
}

function formatSize(bytes: number | null): string {
  if (bytes === null) return "";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

function formatDate(epoch: number | null): string {
  if (epoch === null) return "";
  return new Date(epoch * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

export default function ProjectVersionsPanel({ project, initial }: Props) {
  const [rows, setRows] = useState(initial);
  const [busy, setBusy] = useState<string | null>(null);
  const [result, setResult] = useState<string | null>(null);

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
        setResult(`Error: ${body.error ?? `HTTP ${resp.status}`}`);
      } else {
        setResult(
          `${unlist ? "Unlisted" : "Listed"} ${project} ${v.ver}. Reload to update "latest".`
        );
        setRows((rs) => rs.map((r) => (r.ver === v.ver ? { ...r, unlisted: unlist } : r)));
      }
    } catch (err) {
      setResult(`Network error: ${err}`);
    }
    setBusy(null);
  };

  const onDelete = async (v: ProjectVersion) => {
    if (
      !window.confirm(
        `Delete ${project} ${v.ver}? Its pages and raw archive are removed; ` +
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
        setResult(`Error: ${body.error ?? `HTTP ${resp.status}`}`);
      } else {
        setResult(`Deleted ${project} ${v.ver}.`);
        setRows((rs) => rs.filter((r) => r.ver !== v.ver));
      }
    } catch (err) {
      setResult(`Network error: ${err}`);
    }
    setBusy(null);
  };

  if (rows.length === 0) {
    return <p className="admin-empty">No versions uploaded yet.</p>;
  }
  return (
    <div>
      <table className="admin-stats-table">
        <thead>
          <tr>
            <th>Version</th>
            <th>Size</th>
            <th>Uploaded</th>
            <th>Status</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((v) => (
            <tr key={v.ver}>
              <td>
                {v.ingested ? (
                  <a href={v.href}>
                    <code>{v.ver}</code>
                  </a>
                ) : (
                  <code>{v.ver}</code>
                )}
                {v.latest && " (latest)"}
                {v.ingested && (
                  <>
                    {" "}
                    <a
                      href={`/my-projects/${encodeURIComponent(project)}/${encodeURIComponent(v.ver)}`}
                    >
                      report
                    </a>
                  </>
                )}
              </td>
              <td>{formatSize(v.sizeBytes)}</td>
              <td>{formatDate(v.ingestedAt)}</td>
              <td>{!v.ingested ? "archived, not ingested" : v.unlisted ? "unlisted" : "live"}</td>
              <td>
                {v.archived && (
                  <button type="button" disabled={busy !== null} onClick={() => onToggleListed(v)}>
                    {v.unlisted ? "List" : "Unlist"}
                  </button>
                )}{" "}
                <button
                  className="clear-graphstore-btn"
                  type="button"
                  disabled={busy !== null}
                  onClick={() => onDelete(v)}
                >
                  {busy === v.ver ? "Deleting…" : "Delete"}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {result && <p>{result}</p>}
    </div>
  );
}
