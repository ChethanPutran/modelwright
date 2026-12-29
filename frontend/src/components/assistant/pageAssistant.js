// A screen with an assistant pane of its own (the Pipeline Canvas, Model Studio) tells the floating button about it, so
// the button opens that pane instead of a second chat, and is not shown while the pane is open.
import { useEffect } from 'react';
import { create } from 'zustand';

const NONE = { shown: false, open: null, pipeline: null };

export const usePageAssistantStore = create(() => NONE);

/** `shown`: the screen's pane is open; `open`: opens it (none: the floating chat is used); `pipeline`: its canvas. */
export function usePageAssistant({ shown = false, open = null, pipeline = null }) {
  useEffect(() => {
    usePageAssistantStore.setState({ shown, open, pipeline });
  }, [shown, open, pipeline]);
  useEffect(() => () => usePageAssistantStore.setState(NONE), []);
}
