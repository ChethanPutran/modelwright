// What the floating assistant tells the server about the screen it is asked from (contract AssistantContext, kind
// "page"). Pure, so it is unit tested.

// Never sent: a sign-in answer or a token in the address.
const PRIVATE_PARAMS = ['code', 'state', 'token', 'access_token', 'id_token'];

/** The open screen's address without private parameters. */
export function pagePath(pathname, search = '') {
  const params = new URLSearchParams(search);
  PRIVATE_PARAMS.forEach((key) => params.delete(key));
  const query = params.toString();
  return `${pathname}${query ? `?${query}` : ''}`.slice(0, 1000);
}

/** The context of a message; `pipeline` is the canvas of a screen that shows one. */
export function pageContext({ pathname, search, title, pipeline = null }) {
  const graph = pathname.match(/^\/studio\/models\/([^/]+)$/)?.[1];
  return {
    kind: 'page',
    page: { path: pagePath(pathname, search), title: typeof title === 'string' ? title.slice(0, 200) : '' },
    pipeline,
    graph_id: graph && graph !== 'new' ? decodeURIComponent(graph) : null,
    dataset_ids: null,
  };
}
