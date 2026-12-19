// The live co-editing room of a stored graph (d21 "CoEditing", ISS-0121): WS /model-graphs/{id}/live.
// Local edits go out as GraphOps (liveOps.diffOps) based on the room version; others' batches are applied to the
// working copy (liveOps.applyOps). Presence (avatars, cursors, node tags), the latest changes and comment writes come
// in as frames. The server is the authority: a refused batch resyncs the working copy from the room.
import { useCallback, useEffect, useRef, useState } from 'react';
import { getToken } from '../../services/auth.js';
import { getProjectId } from '../../services/project.js';
import { wsService } from '../../services/websocket.js';
import { applyOps, diffOps } from './liveOps.js';

const SEND_DELAY_MS = 150; // a drag sends its last position, not every frame
const CURSOR_MS = 80;
const PING_MS = 30000;
const RETRY_MS = 3000;
const RECENT = 20;

const roomUrl = (graphId) => {
  const api = import.meta.env.VITE_API_URL || '/api/v1';
  const path = /^https?:\/\//.test(api) ? new URL(api).pathname : api;
  const base = wsService.getWebSocketBase();
  return `${base}${path.replace(/\/+$/, '')}/model-graphs/${encodeURIComponent(graphId)}/live?project=${encodeURIComponent(getProjectId())}`;
};

/**
 * `store`: the studio's zustand store (doc {graphId, pkg, dirty}, remote(fn), setMeta). `enabled`: connect now.
 * Returns {room, connected, sendCursor, sendSelect}; `onEvent({type, ...})` reports conflicts, refusals and comments.
 */
export function useLiveRoom(store, graphId, enabled, onEvent) {
  const [room, setRoom] = useState(null);
  const [connected, setConnected] = useState(false);
  const socket = useRef(null);
  const version = useRef(0);
  const me = useRef(null);
  const sent = useRef(null); // the package the room has, as far as this client knows (sent edits included)
  const timer = useRef(null);
  const cursorAt = useRef(0);
  const counter = useRef(0);
  const pending = useRef(new Set());
  const eventRef = useRef(onEvent);
  useEffect(() => {
    eventRef.current = onEvent;
  }, [onEvent]);

  const send = (frame) => {
    const ws = socket.current;
    if (ws && ws.readyState === 1) ws.send(JSON.stringify(frame));
  };

  const flush = useCallback(() => {
    timer.current = null;
    const doc = store.getState().doc;
    if (!doc || doc.graphId !== graphId || !sent.current) return;
    const ops = diffOps(sent.current, doc.pkg);
    sent.current = doc.pkg;
    if (!ops.length) return;
    counter.current += 1;
    const id = `c_${counter.current}`;
    pending.current.add(id);
    send({ type: 'ops', base_version: version.current, client_op_id: id, ops });
  }, [graphId, store]);

  // Local edits: every change of the working copy not made by a remote batch is sent (debounced).
  useEffect(() => {
    if (!enabled || !graphId) return undefined;
    return store.subscribe((state, prev) => {
      if (state.doc?.pkg === prev.doc?.pkg || state.doc?.graphId !== graphId || state.doc.pkg === sent.current) return;
      if (!timer.current) timer.current = setTimeout(flush, SEND_DELAY_MS);
    });
  }, [enabled, graphId, store, flush]);

  useEffect(() => {
    if (!enabled || !graphId) return undefined;
    let closed = false;
    let ping = null;
    let retry = null;

    let first = true;
    const onRoom = (frame) => {
      version.current = frame.version;
      me.current = frame.connection_id;
      pending.current.clear();
      setRoom(frame.room);
      const doc = store.getState().doc;
      if (first && doc?.graphId === graphId && doc.dirty) {
        // Joining with an unsaved draft of this graph: the draft goes to the room as edits.
        sent.current = frame.package;
        flush();
      } else {
        // Joining, or a resync after a refused or overwritten edit: the room's copy wins.
        sent.current = applyOps(doc?.pkg || frame.package, [{ op: 'replace_package', value: frame.package }]);
        store.getState().remote(() => sent.current);
      }
      first = false;
    };

    const onOps = (frame) => {
      version.current = frame.version;
      if (frame.connection_id === me.current) {
        pending.current.delete(frame.client_op_id);
        if (!pending.current.size && !timer.current) store.getState().setMeta({ dirty: false });
        return;
      }
      // Someone else's batch: applied to what the room has and to the working copy (its unsent edits stay on top).
      sent.current = applyOps(sent.current, frame.ops);
      store.getState().remote((pkg) => applyOps(pkg, frame.ops));
      setRoom((r) => (r
        ? { ...r, version: frame.version, validated_by_server: true, recent_changes: [...(frame.changes || []).reverse(), ...(r.recent_changes || [])].slice(0, RECENT) }
        : r));
      eventRef.current?.(frame);
    };

    const connect = () => {
      const token = getToken();
      const ws = token ? new WebSocket(roomUrl(graphId), ['llm-platform.bearer', token]) : new WebSocket(roomUrl(graphId));
      socket.current = ws;
      ws.onopen = () => {
        setConnected(true);
        ping = setInterval(() => send({ type: 'ping' }), PING_MS);
      };
      ws.onmessage = (event) => {
        let frame;
        try {
          frame = JSON.parse(event.data);
        } catch {
          return;
        }
        if (frame.type === 'room') onRoom(frame);
        else if (frame.type === 'ops') onOps(frame);
        else if (frame.type === 'presence') setRoom((r) => (r ? { ...r, participants: frame.participants } : r));
        else if (frame.type === 'rejected') {
          pending.current.delete(frame.client_op_id);
          eventRef.current?.(frame);
          send({ type: 'sync' });
        } else if (frame.type === 'conflict') {
          eventRef.current?.(frame);
          send({ type: 'sync' }); // the field may differ here: take the room's copy
        } else if (frame.type === 'comment') eventRef.current?.(frame);
      };
      ws.onclose = () => {
        clearInterval(ping);
        first = true;
        setConnected(false);
        if (socket.current === ws) socket.current = null;
        if (!closed) retry = setTimeout(connect, RETRY_MS);
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      clearInterval(ping);
      if (timer.current) {
        clearTimeout(timer.current);
        flush();
      }
      socket.current?.close();
      socket.current = null;
      sent.current = null;
      setRoom(null);
    };
  }, [enabled, graphId, store, flush]);

  const sendCursor = useCallback((point) => {
    const now = Date.now();
    if (point && now - cursorAt.current < CURSOR_MS) return;
    cursorAt.current = now;
    send({ type: 'cursor', cursor: point });
  }, []);
  const sendSelect = useCallback((nodeUid, editing = false) => send({ type: 'select', node_uid: nodeUid, editing }), []);

  return { room, connected, sendCursor, sendSelect };
}
