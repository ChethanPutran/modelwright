// Actions on screens whose backend is planned (d21): a planned endpoint answers with its contract example, so the
// action did nothing. Say so instead of pretending it worked.

export const PLANNED_ACTION_TEXT = 'Not available yet: the backend for this action is planned.';

/** Readable text of an API error (FastAPI detail, or the message). */
export const errorText = (err) => {
  if (typeof err?.detail === 'string') return err.detail;
  if (Array.isArray(err?.detail)) return err.detail.map((d) => d.msg).join('; ');
  if (typeof err?.detail?.message === 'string') return err.detail.message; // e.g. { message, node_id, field }
  return err?.message || 'Request failed';
};

/**
 * A delete the server may refuse because something uses the object (409): the reason is shown with a "Delete anyway"
 * choice, and only on a yes is it sent again with `force`. `remove(force)` makes the call; any other error is returned
 * like `runAction` does.
 */
export async function runGuardedDelete(remove, confirm, doneText) {
  try {
    return { severity: 'success', text: doneText, data: await remove(false) };
  } catch (err) {
    if (err?.httpStatus !== 409) return { severity: 'error', text: errorText(err), data: null };
    const again = await confirm({
      title: 'Delete anyway?',
      message: `${errorText(err)} If you delete it anyway, whatever uses it is left pointing at something that no longer exists.`,
      confirmLabel: 'Delete anyway', destructive: true,
    });
    if (!again) return { severity: 'error', text: errorText(err), data: null };
    return runAction(() => remove(true), doneText);
  }
}

/**
 * Runs an action and returns { severity, text, data } for an Alert: success
 * with `doneText` when it ran, error with the API's message when it failed.
 */
export async function runAction(action, doneText) {
  try {
    const data = await action();
    return { severity: 'success', text: typeof doneText === 'function' ? doneText(data) : doneText, data };
  } catch (err) {
    return { severity: 'error', text: errorText(err), data: null };
  }
}
