// Recorded episodes: what a replay writes about a step, and which steps of a pipeline read them.

/** The dataset kinds that hold episodes; their names are also the artifact kinds of the stages that read them. */
export const EPISODE_KINDS = ['episodes', 'demonstrations'];

/** The return after each step of an episode (the running sum of rewards). */
export function episodeReturns(steps) {
  let total = 0;
  return (steps || []).map((s) => { total += Number(s.reward) || 0; return total; });
}

const numbers = (values) => `[${values.map((v) => (Number.isInteger(v) ? v : Number(v).toFixed(3))).join(', ')}]`;

/** An action as text: a choice, a number, or a list of numbers. */
export const actionText = (action) => (Array.isArray(action) ? numbers(action) : String(action));

/** How an episode ended, or '—' when the data does not say. */
export const endingText = (finished) => (finished === true ? 'Yes' : finished === false ? 'No' : '—');

/** The datasets an input that takes `accept` can read: episodes only where they are asked for, and nothing else there. */
export const datasetsFor = (accept, datasets) => {
  const wanted = (accept || []).filter((kind) => EPISODE_KINDS.includes(kind));
  return datasets.filter((d) => (wanted.length ? wanted.includes(d.kind) : !EPISODE_KINDS.includes(d.kind)));
};
