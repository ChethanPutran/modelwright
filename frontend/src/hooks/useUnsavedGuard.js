// Ask before a page with unsaved edits is left: closing or reloading the tab (beforeunload) and following any link
// inside the app (the app uses BrowserRouter, which has no navigation blocker). Back and forward are not intercepted.
import { useEffect } from 'react';

/** True when a click on an anchor leaves the current page for another one in this app (plain left click, same tab). */
export function leavesPage(event, anchor, origin, currentUrl) {
  if (!anchor || event.defaultPrevented || event.button !== 0) return false;
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return false;
  if (anchor.target && anchor.target !== '_self') return false;
  if (anchor.hasAttribute?.('download')) return false;
  let url;
  try {
    url = new URL(anchor.href, origin);
  } catch {
    return false;
  }
  if (url.origin !== origin) return false;
  return `${url.pathname}${url.search}` !== currentUrl;
}

export const UNSAVED_MESSAGE = 'You have unsaved changes. Leave without saving?';

export default function useUnsavedGuard(dirty) {
  useEffect(() => {
    if (!dirty) return undefined;
    const beforeUnload = (event) => { event.preventDefault(); event.returnValue = ''; };
    const onClick = (event) => {
      const anchor = event.target instanceof Element ? event.target.closest('a[href]') : null;
      const { origin, pathname, search } = window.location;
      if (leavesPage(event, anchor, origin, `${pathname}${search}`) && !window.confirm(UNSAVED_MESSAGE)) {
        event.preventDefault();
        event.stopPropagation();
      }
    };
    window.addEventListener('beforeunload', beforeUnload);
    document.addEventListener('click', onClick, true); // capture: runs before the router's own handler
    return () => {
      window.removeEventListener('beforeunload', beforeUnload);
      document.removeEventListener('click', onClick, true);
    };
  }, [dirty]);
}
