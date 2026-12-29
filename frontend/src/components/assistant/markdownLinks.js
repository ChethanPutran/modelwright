// Where a link in a reply goes: a page of this app opens in place, another website in a new tab, anything else is text.

/** { to } for a page of the app, { href } for a website, null when it must not be a link. */
export function linkTarget(href = '') {
  if (/^\/(?![/\\])/.test(href)) return { to: href };
  if (/^(https?:|mailto:)/i.test(href)) return { href };
  return null;
}
