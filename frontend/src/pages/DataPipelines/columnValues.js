// The text forms the data steps keep column choices in: 'a, b' lists and 'old:new, old2:new2' renames.
export const splitList = (text) => String(text || '').split(',').map((s) => s.trim()).filter(Boolean);
export const parsePairs = (text) => splitList(text).map((part) => {
  const [old, ...rest] = part.split(':');
  return { old: old.trim(), new: rest.join(':').trim() };
});
export const joinPairs = (pairs) => pairs.map((p) => `${p.old}:${p.new}`).join(', ');
