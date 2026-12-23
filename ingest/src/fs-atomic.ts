/**
 * Crash-safe file replacement for the store backends.
 *
 * Bytes go to a temp file first and are renamed over the target, so a reader
 * (possibly in another process) sees the old file or the new one, never a
 * truncated one, and a crash leaves the old file in place.
 */
import { randomUUID } from "node:crypto";
import { mkdir, open, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";

/**
 * Directory for in-flight writes, at the store root: on the target's
 * filesystem (`rename` needs that) but outside every bundle's directory, so a
 * file left by a crash never shows up in a listing.
 */
const TMP_DIR = "_tmp";

export async function writeFileAtomic(
  root: string,
  target: string,
  bytes: Uint8Array | string,
  opts: {
    /**
     * Also flush to disk, so the write survives a power loss and not only a
     * process crash. Slow; for data that cannot be rebuilt.
     */
    durable?: boolean;
  } = {},
): Promise<void> {
  const tmpDir = join(root, TMP_DIR);
  await mkdir(tmpDir, { recursive: true });
  await mkdir(dirname(target), { recursive: true });
  const tmp = join(tmpDir, randomUUID());
  try {
    const file = await open(tmp, "wx");
    try {
      await file.writeFile(bytes);
      if (opts.durable) await file.sync();
    } finally {
      await file.close();
    }
    await rename(tmp, target);
  } catch (err) {
    await rm(tmp, { force: true });
    throw err;
  }
  if (opts.durable) await syncDir(dirname(target));
}

/** Flush a directory entry, making a rename inside it durable. */
async function syncDir(dir: string): Promise<void> {
  const handle = await open(dir, "r");
  try {
    await handle.sync();
  } finally {
    await handle.close();
  }
}
