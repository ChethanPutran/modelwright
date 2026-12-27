// Finding a page's button or field by the name the user reads on it, for the numbers of a tour step's instructions.

const CONTROLS = 'button, a, input, [role="tab"], [role="button"]';

/** A name without what only decorates it: "+ New Component" and "Upload…" are "new component" and "upload". */
export const plainName = (name) => (name || '').replace(/\s+/g, ' ').replace(/^\s*\+\s*/, '').replace(/[….\s]+$/, '').toLowerCase();

const nameOf = (el) => el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.textContent;

/** The first name of `names` that a visible control under `roots` has: that control, or null. */
export function findControl(names, roots) {
  const controls = [...roots].flatMap((root) => [...root.querySelectorAll(CONTROLS)]);
  for (const name of names) {
    const wanted = plainName(name);
    const found = controls.find((el) => plainName(nameOf(el)) === wanted && el.getClientRects().length > 0);
    if (found) return found;
  }
  return null;
}
