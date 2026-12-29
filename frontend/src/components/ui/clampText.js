// A long value wraps, and past three lines is cut with an ellipsis (give the element a `title` with the full text), so
// it never widens its grid column or pushes its neighbours out of line.
export const CLAMP = {
  minWidth: 0, overflow: 'hidden', overflowWrap: 'anywhere', display: '-webkit-box', WebkitBoxOrient: 'vertical', WebkitLineClamp: 3,
};
