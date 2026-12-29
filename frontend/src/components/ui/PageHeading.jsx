// The toolbar heading of a screen: a title and a grey subtitle line (the design's 52 px pane header). Without it the
// toolbar shows the screen name from the sidebar. `children` are small controls that belong to the heading; they go
// with the toolbar actions. `beside` (optional) goes right after the title, e.g. a view switcher. `wrap` (optional)
// lets actions that do not fit move to a second toolbar row, as some designs draw it; "narrow" does so only under
// 1440 px. `tag` is a small purple label
// after the title ('PREVIEW'); `back` ({ to, label }) is a link before the title to the screen this one was opened from
// ('Run #11 ›'). `untitled` leaves the toolbar without a title, for a screen whose design starts its toolbar with
// controls (`beside`).
import { useContext, useEffect } from 'react';
import { createPortal } from 'react-dom';
import { PageChromeContext } from './pageChrome';
import ToolbarActions from './ToolbarActions';

export default function PageHeading({ title, subtitle, tag, back, beside = null, wrap = false, untitled = false, children }) {
  const chrome = useContext(PageChromeContext);
  const setHeading = chrome?.setHeading;
  useEffect(() => {
    if (!setHeading) return undefined;
    setHeading({ title, subtitle, wrap, tag, backTo: back?.to, backLabel: back?.label, untitled });
    return () => setHeading(null);
  }, [setHeading, title, subtitle, wrap, tag, back?.to, back?.label, untitled]);
  return (
    <>
      {beside && chrome?.besideSlot ? createPortal(beside, chrome.besideSlot) : null}
      {children ? <ToolbarActions>{children}</ToolbarActions> : null}
    </>
  );
}
