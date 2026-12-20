// `const [confirm, dialog] = useConfirm()`: the promise-based way to ask with ConfirmDialog (see there). Render `dialog`
// once in the screen.
import { useCallback, useRef, useState } from 'react';
import ConfirmDialog from './ConfirmDialog';

export default function useConfirm() {
  const [request, setRequest] = useState(null);
  const resolver = useRef(null);
  const seq = useRef(0);
  const confirm = useCallback((options) => new Promise((resolve) => {
    resolver.current = resolve;
    seq.current += 1;
    setRequest({ ...options, key: seq.current });
  }), []);
  const settle = (answer) => {
    resolver.current?.(answer);
    resolver.current = null;
    setRequest(null);
  };
  const dialog = request ? (
    <ConfirmDialog
      key={request.key}
      open
      title={request.title}
      message={request.message}
      confirmLabel={request.confirmLabel}
      destructive={request.destructive}
      input={request.input}
      checkbox={request.checkbox}
      onConfirm={settle}
      onCancel={() => settle(request.input ? null : false)}
    />
  ) : null;
  return [confirm, dialog];
}
