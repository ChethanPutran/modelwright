// Identical reads asked for at the same moment share one call: the first starts it, the others wait for its answer.
// Once it has answered (or failed) the next ask starts a new one, so nothing is ever served from the past.

/** The call in flight under `key`, or the one `start()` begins (and forgets when it settles). */
export function shareInflight(calls, key, start) {
  const running = calls.get(key);
  if (running) return running;
  const call = Promise.resolve(start()).finally(() => calls.delete(key));
  calls.set(key, call);
  return call;
}
