// The text side of @mention autocomplete: which "@query" the caret is in, which members match it, and what the text
// becomes when one is picked. Pure, so it is tested without a browser. The members and their handles come from
// GET /comments/mentionable (the server decides who can be mentioned and what each one's handle is).

export const MAX_OPTIONS = 6;

/** Text split at its "@handles", which are kept as parts: letters of any script, digits, dots and dashes. */
export const splitHandles = (text) => text.split(/(@[\p{L}\p{N}][\p{L}\p{M}\p{N}._-]*)/gu);

/** The "@query" the caret is inside, as { start, query }, or null. `start` is the index of the "@". */
export function activeMention(text, caret) {
  const before = text.slice(0, caret);
  const found = /(^|[^\p{L}\p{M}\p{N}_@.])@([\p{L}\p{M}\p{N}._-]*)$/u.exec(before);
  if (!found) return null;
  return { start: caret - found[2].length - 1, query: found[2] };
}

const words = (member) => [
  ...String(member.name || '').toLowerCase().split(/\s+/).filter(Boolean),
  String(member.email || '').split('@')[0].toLowerCase(),
].filter(Boolean);

/** Members whose handle, a word of their name or their email name starts with the query (handle matches first). */
export function matchMembers(members, query, limit = MAX_OPTIONS) {
  const q = query.toLowerCase();
  const rank = (m) => {
    if (String(m.handle).toLowerCase().startsWith(q)) return 0;
    if (words(m).some((w) => w.startsWith(q))) return 1;
    return -1;
  };
  return (members || [])
    .map((m) => [m, rank(m)])
    .filter(([, r]) => r >= 0)
    .sort((a, b) => a[1] - b[1])
    .slice(0, limit)
    .map(([m]) => m);
}

/** The text with the "@query" at `start` (up to `caret`) replaced by "@handle " and the new caret position. */
export function insertMention(text, caret, start, handle) {
  const inserted = `@${handle} `;
  const rest = text.slice(caret).replace(/^ /, '');
  return { text: text.slice(0, start) + inserted + rest, caret: start + inserted.length };
}
