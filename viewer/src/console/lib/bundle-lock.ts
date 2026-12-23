/**
 * Serialises writes to one (pkg, ver).
 *
 * An upload touches the raw archive, the blobs and the graph in turn. Two
 * writers of the same version interleaving there (two uploads, an upload and
 * a delete) would leave a mix of both, so each takes this lock around all of
 * its writes. In memory is enough: one process owns every write to the store.
 */
const tails = new Map<string, Promise<void>>();

/** Run `fn` once every earlier holder of the (pkg, ver) lock has settled. */
export async function withBundleLock<T>(
  pkg: string,
  ver: string,
  fn: () => Promise<T>
): Promise<T> {
  const key = `${pkg}/${ver}`;
  const result = (tails.get(key) ?? Promise.resolve()).then(fn);
  const tail = result.then(
    () => {},
    () => {}
  );
  tails.set(key, tail);
  try {
    return await result;
  } finally {
    if (tails.get(key) === tail) tails.delete(key);
  }
}
