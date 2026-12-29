// Model Studio (docs/design/d10-visual-editor.md): draw a model graph, see every edge's shape checked by the backend,
// fix problems in one click, read the generated PyTorch and confirm it with a dry-run.
// The MGIR document is the source of truth; React Flow is a controlled view of it.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { Background, BackgroundVariant, ReactFlow, ReactFlowProvider, useReactFlow, useViewport } from '@xyflow/react';
import AlignGuideLines from '../../components/ui/AlignGuideLines';
import { centredPosition, snapChanges } from '../../utils/alignGuides';
import '@xyflow/react/dist/style.css';
import { Alert, Box, Button, CircularProgress, Divider, Menu, MenuItem, Snackbar, Tooltip, Typography } from '@mui/material';
import { useTheme } from '@mui/material/styles';

import { apiService } from '../../services/api.jsx';
import { STORAGE_PREFIX, usePersistentState } from '../../hooks/usePersistentState.js';
import useClock from '../../hooks/useClock.js';
import { setBuilderPrefill } from '../../utils/builderPrefill.js';
import Palette from './components/Palette.jsx';
import Inspector from './components/Inspector.jsx';
import BottomPanel from './components/BottomPanel.jsx';
import GraphDialog from './components/GraphDialog.jsx';
import { usePageAssistant } from '../../components/assistant/pageAssistant.js';
import { VIEWS } from './components/studioViews.js';
import CodeView from './components/views/CodeView.jsx';
import ValidationPanel from './components/views/ValidationPanel.jsx';
import CommentsPanel from './components/views/CommentsPanel.jsx';
import { plural, useLoad } from './components/views/viewUtils.js';
import { listComments } from './api.js';
import { useLiveRoom } from './useLiveRoom.js';
import { mergeComment } from './liveOps.js';
import { LiveCursors, LiveNotices, LiveStatus } from './components/views/LivePresence.jsx';
import { nodePresence } from './components/views/livePresence.js';
import { ComponentNode, GraphInputNode, GraphOutputNode, ShapeEdge, SubgraphFrameNode } from './components/StudioNodes.jsx';
import { CARD_BOTTOM, CARD_TOP, DRAG_TYPE, VALIDATE_DEBOUNCE_MS, connectionPort } from './constants.js';
import {
  GRAPH_IN,
  GRAPH_OUT,
  addGraphPort,
  addNode,
  addDiscriminator,
  addObjective,
  applyFix,
  applyPositions,
  connect,
  definitionRole,
  edgeId,
  editingDefinition,
  editingName,
  expandInstance,
  groupIntoSubgraph,
  instancePreview,
  mainDefinitionName,
  moveNode,
  parseEndpoint,
  removeElements,
  renameNode,
  renamePort,
  sanitizeName,
  setInputType,
  setDefinitionParams,
  setParam,
  setSymbolExample,
  setEditing,
  tidyLayout,
  withDefinitions,
} from './mgirOps.js';
import { elkLayout } from './layout.js';
import { createStudioStore } from './store.js';
import { projectStorageKey } from '../../services/project.js';
import { CanvasZoomControls, DesignIcon, InspectorPane, PageHeading, PaletteSheet, SegmentedControl, ZOOM_DURATION_MS, fullBleedSx, useConfirm } from '../../components/ui';
import { formatBytes, formatCount } from '../../utils/format';
import { runGuardedDelete } from '../../utils/plannedAction';
import { firstView } from './firstView.js';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { blankTemplate } from './blankTemplate';
import { ShareOutlined, FileDownloadOutlined } from '@mui/icons-material';

// The unsaved draft belongs to the current project (switching projects reloads the app).
const DOC_KEY = STORAGE_PREFIX + projectStorageKey('modelStudio.doc');
// Readable zoom: tall graphs are scrolled rather than shrunk to illegible size.
const COLLAPSED_HEIGHT = 80; // approximate height of a closed instance node
const FIT_VIEW = { padding: '2.5%', minZoom: 0.5, maxZoom: 1 };
const edgeTypes = { shape: ShapeEdge };
const nodeTypes = {
  component: ComponentNode,
  graphInput: GraphInputNode,
  graphOutput: GraphOutputNode,
  subgraphFrame: SubgraphFrameNode,
};

const readStoredDoc = () => {
  try {
    const doc = JSON.parse(window.localStorage.getItem(DOC_KEY) || 'null');
    return doc?.pkg?.definitions ? doc : null;
  } catch {
    return null;
  }
};

// Module-level store: the document and its history survive leaving the page and coming back.
const useStudioStore = createStudioStore(readStoredDoc());

const semanticKey = (pkg) => {
  if (!pkg) return '';
  const { layout: _layout, ...rest } = pkg;
  return JSON.stringify(rest);
};

const errorText = (err) => err?.detail || err?.message || String(err);

const endpointKey = (ep) => {
  const e = parseEndpoint(ep);
  if (!e) return null;
  return e.node === GRAPH_IN || e.node === GRAPH_OUT ? { node: `${e.node}:${e.port}`, handle: e.port } : { node: e.node, handle: e.port };
};

function Studio({ graphId }) {
  const navigate = useNavigate();
  const params = useParams();
  // The graph in the URL (/studio/models/:graphId), or the one a sheet over the studio names (?graph=).
  // /studio/models/new is the working copy that is not saved yet; /studio/models is the list of graphs.
  const isNewCopy = (graphId ?? params.graphId) === 'new';
  const routeGraphId = isNewCopy ? undefined : graphId ?? params.graphId;
  const flow = useReactFlow();
  const canvasRef = useRef(null);
  // The first view of a graph (firstView.js): 100 % when it fits, else fitted, but not below a readable zoom.
  const showGraph = useCallback(() => {
    const el = canvasRef.current;
    const all = flow.getNodes();
    const view = el && all.length ? firstView(flow.getNodesBounds(all), { width: el.clientWidth, height: el.clientHeight }) : { fit: true };
    if (view.viewport) flow.setViewport(view.viewport);
    else flow.fitView(FIT_VIEW);
  }, [flow]);

  const [catalog, setCatalog] = useState(null);
  // Run target for validation passes P4/P5; the choices come from the backend (GraphTarget schema).
  const [target, setTarget] = usePersistentState('studio.target', {}, (v) => v !== null && typeof v === 'object');
  const targetKey = JSON.stringify(target);
  const [templates, setTemplates] = useState([]);
  const [loadError, setLoadError] = useState(null);
  const [reloadTick, setReloadTick] = useState(0);

  // The document {graphId, pkg, dirty} and its patch history (store.js); only the document is persisted.
  const doc = useStudioStore((s) => s.doc);
  const canUndo = useStudioStore((s) => s.past.length > 0);
  const canRedo = useStudioStore((s) => s.future.length > 0);
  const { load, commit, replace, beginGesture, endGesture, view, setMeta, undo, redo } = useStudioStore.getState();
  const pkg = doc?.pkg;
  const definition = useMemo(() => (pkg ? editingDefinition(pkg) : null), [pkg]);
  // Comment threads of a stored graph: the Comments tab and the numbered pins on their nodes (d21 "CoEditing").
  const comments = useLoad(() => listComments(doc.graphId), doc?.graphId || null);
  const pins = useMemo(() => {
    const byNode = {};
    (comments.data?.threads || []).filter((c) => !c.resolved).forEach((c) => {
      const n = definition?.nodes?.find((x) => (x.uid && x.uid === c.node_uid) || x.id === c.node_uid);
      if (n && !byNode[n.id]) byNode[n.id] = c;
    });
    return byNode;
  }, [comments.data, definition]);
  const defName = pkg ? editingName(pkg) : null;
  const isMain = pkg ? defName === mainDefinitionName(pkg) : true;

  // Selected canvas keys; the inspector shows the selection when exactly one is selected.
  const [selected, setSelected] = useState([]);
  const selection = selected.length === 1 ? selected[0] : null;
  const setSelection = useCallback((id) => setSelected(id ? [id] : []), []);
  const [measured, setMeasured] = useState({});
  const [guides, setGuides] = useState([]); // alignment lines of a card being dragged
  const heldRef = useRef(null); // where the guides hold it
  const [reportState, setReportState] = useState({ key: null, report: null });
  const [dryRunState, setDryRunState] = useState({ key: null, result: null, running: false });
  // Graph | Split | Code (the code view next to or instead of the canvas); the right panel's tab; a full-window view.
  const [mode, setMode] = useState('graph');
  const [panel, setPanel] = useState('inspector');
  // A full-window view is part of the URL (?view=diff), so the browser's Back button returns to the canvas.
  const [searchParams, setSearchParams] = useSearchParams();
  const fullView = searchParams.get('view');
  const setFullView = (key) => setSearchParams(key ? { view: key } : {});
  const FullView = VIEWS.find((v) => v.key === fullView)?.View;
  // The floating assistant button opens the studio's own Assistant view.
  const openAssistant = useCallback(() => setSearchParams({ view: 'assistant' }), [setSearchParams]);
  usePageAssistant({ shown: fullView === 'assistant', open: openAssistant });
  const [menu, setMenu] = useState(null);
  const [revisions, setRevisions] = useState(null);
  // The revision the working copy was loaded or last saved at, sent with a save so a newer save by someone else is a 409.
  const baseRevisionRef = useRef(null);
  const theme = useTheme();
  // Collaborating (the Comments or History tab): the live room's presence is drawn on the canvas and in the toolbar.
  const collaborating = mode === 'graph' && (panel === 'comments' || panel === 'history');
  const [toast, setToast] = useState(null);
  const [confirm, confirmDialog] = useConfirm();
  // The live room of a stored graph (ISS-0121): others' edits arrive as operations, presence as frames.
  const setComments = comments.setData;
  const onLiveEvent = useCallback(
    (frame) => {
      if (frame.type === 'comment') setComments((data) => mergeComment(data, frame.event, frame.comment));
      else if (frame.type === 'rejected') setToast({ severity: 'warning', text: `Your change was not applied: ${frame.reason}` });
      else if (frame.type === 'conflict') {
        setToast({ severity: 'info', text: `${frame.winner?.name || 'Someone'} changed ${frame.setting || 'this node'} of ${frame.node_uid} at the same time; the latest change is kept` });
      }
    },
    [setComments],
  );
  const liveRoom = useLiveRoom(useStudioStore, doc?.graphId || null, Boolean(doc?.graphId), onLiveEvent);
  const live = { data: liveRoom.room };
  // Co-editors' cursors, node tags and changes are drawn whenever someone else is in the room.
  const withOthers = (liveRoom.room?.participants || []).some((p) => !p.you);
  const showPresence = collaborating || withOthers;
  const presence = useMemo(() => (showPresence ? nodePresence(liveRoom.room, theme) : {}), [showPresence, liveRoom.room, theme]);
  const { sendSelect, sendCursor, connected: liveConnected } = liveRoom;
  // The node this person has selected is tagged with their name on the others' canvases.
  const selectedUid = useMemo(() => {
    const n = definition?.nodes?.find((x) => x.id === selection);
    return n ? n.uid || n.id : null;
  }, [definition, selection]);
  useEffect(() => {
    if (liveConnected) sendSelect(selectedUid);
  }, [liveConnected, selectedUid, sendSelect]);
  // The palette and the side panel change the canvas's size: show the graph again for the new size.
  const reviewingPanel = panel !== 'inspector';
  useEffect(() => {
    const t = setTimeout(showGraph, 50);
    return () => clearTimeout(t);
  }, [mode, reviewingPanel, showGraph]);
  // Reviewing problems, the subtitle says how long ago the server validated the working copy; a 1 s clock drives it.
  const now = useClock(panel === 'problems');
  const [dialog, setDialog] = useState(null);
  const [saved, setSaved] = useState({ items: [], loading: false, error: null });
  const [saving, setSaving] = useState(false);

  // The edited definition is part of the key: switching definitions re-validates.
  const key = useMemo(() => `${semanticKey(pkg)}|${pkg ? editingName(pkg) : ''}`, [pkg]);
  const studioCatalog = useMemo(() => withDefinitions(catalog, pkg), [catalog, pkg]);
  const report = reportState.report;
  const validating = reportState.key !== key;

  // ---- loading ---------------------------------------------------------------------------------------------------
  useEffect(() => {
    let alive = true;
    Promise.all([apiService.getModelComponents(), apiService.getModelTemplates()])
      .then(([components, tmpl]) => {
        if (!alive) return;
        const byId = Object.fromEntries(components.components.map((c) => [c.id, c]));
        setCatalog({ ...components, byId });
        setTemplates(tmpl);
        setLoadError(null);
        // A new working copy starts from the blank graph (the list may also hold ranked choices without a package).
        const starter = blankTemplate(tmpl);
        if (!useStudioStore.getState().doc && starter) {
          load({ graphId: null, pkg: structuredClone(starter.package), dirty: true });
        }
      })
      .catch((err) => alive && setLoadError(errorText(err)));
    return () => {
      alive = false;
    };
  }, [reloadTick]);

  // /studio/models/new is a new, unsaved model: when the studio still holds a saved graph (kept across visits), start
  // over from the blank graph instead of showing that model under the "unsaved" name.
  useEffect(() => {
    if (!isNewCopy || !templates.length || !useStudioStore.getState().doc?.graphId) return;
    const blank = blankTemplate(templates);
    if (blank) load({ graphId: null, pkg: structuredClone(blank.package), dirty: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isNewCopy, templates]);

  // Open the graph named in the URL (/studio/models/:graphId).
  useEffect(() => {
    if (!routeGraphId) return undefined;
    // The working copy may already be this graph (kept across visits): then only its revision count is read.
    const current = routeGraphId === useStudioStore.getState().doc?.graphId;
    let alive = true;
    apiService
      .getModelGraph(routeGraphId)
      .then((g) => {
        if (!alive) return;
        setRevisions(g.revision_count ?? null);
        if (!current || !baseRevisionRef.current) baseRevisionRef.current = g.revision ?? null;
        if (current) return;
        load({ graphId: g.id, pkg: g.package, dirty: false });
        setTimeout(showGraph, 50);
      })
      .catch((err) => alive && setToast({ severity: 'error', text: `Could not open ${routeGraphId}: ${errorText(err)}` }));
    return () => {
      alive = false;
    };
    // Only react to the URL; the current graph id is read at that moment.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeGraphId]);

  useEffect(() => {
    try {
      if (doc) window.localStorage.setItem(DOC_KEY, JSON.stringify(doc));
    } catch {
      // storage full or disabled: keep working in memory
    }
  }, [doc]);

  // ---- validation (debounced; layout changes do not trigger it) ------------------------------------------------------
  useEffect(() => {
    if (!pkg) return undefined;
    let alive = true;
    const timer = setTimeout(() => {
      apiService
        .validateModelGraph(pkg, { definition: isMain ? null : defName, target: isMain ? target : null })
        .then((r) => alive && setReportState({ key, report: r, at: Date.now() }))
        .catch((err) =>
          alive &&
          setReportState({
            key,
            report: {
              valid: false,
              diagnostics: [{ code: 'E-SCHEMA', severity: 'error', message: formatSchemaError(err) }],
              counts: { errors: 1, warnings: 0 },
            },
          }),
        );
    }, VALIDATE_DEBOUNCE_MS);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
    // `key` captures every semantic change of `pkg`; `targetKey` every change of the run target.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, targetKey]);

  // ---- history (store.js: Immer patches; a node drag is one gesture, one entry) ----------------------------------
  useEffect(() => {
    const onKey = (e) => {
      if (!(e.ctrlKey || e.metaKey) || e.target?.tagName === 'INPUT' || e.target?.tagName === 'TEXTAREA') return;
      if (e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if (e.key.toLowerCase() === 'y') {
        e.preventDefault();
        redo();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [undo, redo]);

  // Switching the edited definition is a view change: no undo step, no unsaved-changes flag.
  const showDefinition = useCallback(
    (name) => {
      view((p) => setEditing(p, name));
      setSelected([]);
      setTimeout(showGraph, 50);
    },
    [showGraph, view],
  );

  // Subgraph instances opened in place on the parent canvas (a view state per edited definition, d10 §7).
  const [peeked, setPeeked] = useState({});
  const openInstances = useMemo(() => new Set(peeked[defName] || []), [peeked, defName]);
  const togglePeek = useCallback(
    (nodeId) =>
      setPeeked((all) => {
        const ids = all[defName] || [];
        return { ...all, [defName]: ids.includes(nodeId) ? ids.filter((x) => x !== nodeId) : [...ids, nodeId] };
      }),
    [defName],
  );

  // ---- derived canvas ----------------------------------------------------------------------------------------------
  const severities = useMemo(() => {
    const out = {};
    (report?.diagnostics || []).forEach((d) => {
      const target = d.node || (d.port ? `${GRAPH_IN}:${d.port}` : null);
      if (!target || (d.severity !== 'error' && d.severity !== 'warning')) return;
      if (out[target] !== 'error') out[target] = d.severity;
    });
    return out;
  }, [report]);

  // Open instances push the nodes below them down by the extra height of their frame (display only; drags are
  // mapped back in onNodesChange), so the parent graph stays readable around them.
  const shifts = useMemo(() => {
    const out = {};
    if (!definition || !openInstances.size) return out;
    const layout = pkg.layout?.[defName] || {};
    const keys = [
      ...definition.inputs.map((p) => `${GRAPH_IN}:${p.name}`),
      ...definition.nodes.map((n) => n.id),
      ...definition.outputs.map((p) => `${GRAPH_OUT}:${p.name}`),
    ];
    definition.nodes.forEach((n) => {
      const at = layout[n.id];
      const preview = at && openInstances.has(n.id) ? instancePreview(pkg, n, measured) : null;
      if (!preview) return;
      const extra = preview.height - COLLAPSED_HEIGHT;
      keys.forEach((k) => {
        if (k !== n.id && layout[k] && layout[k][1] > at[1]) out[k] = (out[k] || 0) + extra;
      });
    });
    return out;
  }, [definition, openInstances, pkg, defName, measured]);

  // The definition's layout may ask for cards (d09 §5.1): titled boxes with side-to-side edges.
  const card = pkg?.layout?.$view?.[defName]?.nodes === 'card';
  // The loss the model's output is trained with, from the objective graph (its loss component, e.g. "cross-entropy").
  const objectiveDef = isMain ? pkg?.definitions?.[pkg.submodels?.objective?.definition] : null;
  const lossManifest = objectiveDef?.nodes?.map((n) => studioCatalog?.byId?.[n.op]).find((m) => m?.category === 'loss');
  const objectiveRole = lossManifest ? lossManifest.label.replace(/ loss$/i, '').toLowerCase() : null;
  const nodes = useMemo(() => {
    if (!definition || !studioCatalog) return [];
    const layout = pkg.layout?.[defName] || {};
    const position = (k, i) => {
      const p = layout[k];
      return p ? { x: p[0], y: p[1] + (shifts[k] || 0) } : { x: 0, y: i * 110 };
    };
    const base = (id, type, i, data) => ({
      id,
      type,
      position: position(id, i),
      data,
      selected: selected.includes(id),
      measured: measured[id],
    });
    return [
      ...definition.inputs.map((p, i) =>
        base(`${GRAPH_IN}:${p.name}`, 'graphInput', i, {
          port: p,
          described: report?.inputs?.[p.name],
          severity: severities[`${GRAPH_IN}:${p.name}`],
          card,
        }),
      ),
      ...definition.nodes.map((n, i) => {
        const preview = openInstances.has(n.id) ? instancePreview(pkg, n, measured) : null;
        const data = { node: n, manifest: studioCatalog.byId[n.op], info: report?.nodes?.[n.id], severity: severities[n.id], pin: pins[n.id], card, presence: n.uid ? presence[n.uid] : null };
        if (!preview) return base(n.id, 'component', i + 1, data);
        return {
          ...base(n.id, 'subgraphFrame', i + 1, {
            ...data,
            onCollapse: () => togglePeek(n.id),
            onOpen: () => showDefinition(n.op),
          }),
          width: preview.width,
          height: preview.height,
          measured: undefined,
        };
      }),
      ...definition.outputs.map((p, i) =>
        base(`${GRAPH_OUT}:${p.name}`, 'graphOutput', definition.nodes.length + i + 1, {
          port: p,
          described: report?.outputs?.[p.name],
          card,
          // The model's first output feeds the objective: "output → cross-entropy".
          role: i === 0 ? objectiveRole : null,
        }),
      ),
      // Children after their frames (React Flow needs parents first); read-only.
      ...definition.nodes.flatMap((n) => {
        const preview = openInstances.has(n.id) ? instancePreview(pkg, n, measured) : null;
        return (preview?.children || []).map((c) => ({
          id: c.id,
          type: c.kind,
          parentId: n.id,
          extent: 'parent',
          position: c.position,
          draggable: false,
          selectable: false,
          connectable: false,
          deletable: false,
          measured: measured[c.id],
          data: c.node ? { node: c.node, manifest: studioCatalog.byId[c.node.op] } : { port: c.port },
        }));
      }),
    ];
  }, [definition, studioCatalog, pkg, defName, selected, measured, report, severities, openInstances, togglePeek, showDefinition, shifts, pins, card, presence, objectiveRole]);

  const edges = useMemo(() => {
    if (!definition) return [];
    const layout = pkg.layout?.[defName] || {};
    const types = Object.fromEntries((report?.edges || []).map((e) => [`${e.src}->${e.dst}`, e.type]));
    // A second edge out of the same port is a skip connection: drawn in purple with a "skip" label.
    const seen = new Set();
    // An edge into a port with an error (a shape mismatch) is drawn red and dashed, its label on red.
    const broken = new Map(
      (report?.diagnostics || [])
        .filter((d) => d.severity === 'error' && d.node && d.port)
        .map((d) => [`${d.node}:${d.port}`, d.actual && d.expected ? `${d.actual} → expects ${d.expected}` : null]),
    );
    return definition.edges
      .map((e) => {
        const s = endpointKey(e.src);
        const t = endpointKey(e.dst);
        if (!s || !t) return null;
        const type = types[edgeId(e)];
        const skip = seen.has(e.src) && !card;
        seen.add(e.src);
        // Cards: an edge along a row joins their sides, one between rows runs from bottom to top.
        const across = card && layout[s.node] && layout[t.node] && layout[s.node][1] !== layout[t.node][1];
        const shape = type?.shape ? `[${type.shape.join(card ? ',' : ', ')}]` : type?.label;
        return {
          id: edgeId(e),
          type: 'shape',
          source: s.node,
          sourceHandle: across ? `${s.handle}${CARD_BOTTOM}` : s.handle,
          target: t.node,
          targetHandle: across ? `${t.handle}${CARD_TOP}` : t.handle,
          data: { skip, error: broken.has(e.dst), card },
          label: broken.get(e.dst) || (skip ? 'skip' : shape),
        };
      })
      .filter(Boolean)
      .concat(
        definition.nodes.flatMap((n) => {
          const preview = openInstances.has(n.id) ? instancePreview(pkg, n) : null;
          return (preview?.edges || []).map((e) => ({
            id: e.id,
            source: e.source.node,
            sourceHandle: e.source.handle,
            target: e.target.node,
            targetHandle: e.target.handle,
            selectable: false,
            deletable: false,
            zIndex: 1,
            style: { strokeWidth: 1.25, strokeDasharray: '4 3' },
          }));
        }),
      );
  }, [definition, report, openInstances, pkg, defName, card]);

  // ---- canvas events -----------------------------------------------------------------------------------------------
  const onNodesChange = useCallback(
    (raw) => {
      // A dragged card snaps onto the edges and centres of the others (guide lines shown while it does).
      const changes = snapChanges(raw.toArray(), nodes, flow.getZoom(), setGuides, heldRef);
      const dims = {};
      changes.forEach((c) => {
        if (c.type === 'dimensions' && c.dimensions) dims[c.id] = c.dimensions;
        if (c.type === 'position' && c.position) {
          const position = shifts[c.id] ? { ...c.position, y: c.position.y - shifts[c.id] } : c.position;
          replace((p) => moveNode(p, c.id, position));
        }
        if (c.type === 'select') {
          setSelected((s) => (c.selected ? (s.includes(c.id) ? s : [...s, c.id]) : s.filter((x) => x !== c.id)));
        }
      });
      if (Object.keys(dims).length) setMeasured((m) => ({ ...m, ...dims }));
    },
    [replace, shifts, nodes, flow],
  );

  const onEdgesChange = useCallback(() => {}, []);

  const remove = useCallback(
    (nodeIds, edgeIds = []) => {
      commit((p) => removeElements(p, nodeIds, edgeIds));
      setSelected((s) => s.filter((x) => !nodeIds.includes(x)));
    },
    [commit],
  );

  const sourceExample = useCallback(
    (src) => {
      const e = parseEndpoint(src);
      if (!e || !report) return null;
      if (e.node === GRAPH_IN) return report.inputs?.[e.port]?.example || null;
      return report.nodes?.[e.node]?.outputs?.[e.port]?.example || null;
    },
    [report],
  );

  const onConnect = useCallback(
    (raw) => {
      // Cards have two handles per port (side and top/bottom); both stand for the port.
      const conn = { ...raw, sourceHandle: connectionPort(raw.sourceHandle), targetHandle: connectionPort(raw.targetHandle) };
      const src = conn.source.startsWith(`${GRAPH_IN}:`) ? conn.source : `${conn.source}:${conn.sourceHandle}`;
      const dst = conn.target.startsWith(`${GRAPH_OUT}:`) ? conn.target : `${conn.target}:${conn.targetHandle}`;
      const example = sourceExample(src);
      commit((p) => {
        let next = connect(p, src, dst);
        // Fill parameters that follow the incoming shape (x-infer-from) unless the user changed them.
        const node = editingDefinition(next).nodes.find((n) => n.id === conn.target);
        const schema = node && studioCatalog?.byId[node.op]?.params_schema;
        if (node && schema && example) {
          Object.entries(schema.properties).forEach(([name, prop]) => {
            const [port, axisText] = (prop['x-infer-from'] || '').split(':');
            if (port !== conn.targetHandle) return;
            const axis = Number(axisText);
            const value = example[axis < 0 ? example.length + axis : axis];
            const current = node.params?.[name];
            if (typeof value === 'number' && (current === undefined || current === prop['x-suggested'])) {
              next = setParam(next, node.id, name, value);
            }
          });
        }
        return next;
      });
    },
    [commit, sourceExample, studioCatalog],
  );

  const addAt = useCallback(
    (componentId, position) => {
      const manifest = studioCatalog?.byId[componentId];
      if (!manifest) return;
      let created = null;
      commit((p) => {
        const result = addNode(p, manifest, position);
        created = result.id;
        return result.pkg;
      });
      if (created) setSelection(created);
    },
    [studioCatalog, commit, setSelection],
  );

  const centerPosition = useCallback(() => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    // The middle of what the canvas shows, stepped aside from a card already there.
    const middle = flow.screenToFlowPosition({ x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 });
    return centredPosition(middle, nodes, { w: 190, h: 80 });
  }, [flow, nodes]);

  const onDrop = useCallback(
    (e) => {
      e.preventDefault();
      const id = e.dataTransfer.getData(DRAG_TYPE);
      if (id) addAt(id, flow.screenToFlowPosition({ x: e.clientX, y: e.clientY }));
    },
    [addAt, flow],
  );

  const handlers = useMemo(
    () => ({
      setParam: (nodeId, name, value) => commit((p) => setParam(p, nodeId, name, value)),
      renameNode: (oldId, newId) => {
        commit((p) => renameNode(p, oldId, newId));
        setSelection(newId);
      },
      renamePort: (kind, oldName, newName) => {
        commit((p) => renamePort(p, kind, oldName, newName));
        setSelection(`${kind}:${newName}`);
      },
      setInputType: (name, type) => commit((p) => setInputType(p, name, type)),
      setSymbol: (name, example) => commit((p) => setSymbolExample(p, name, example)),
      renameModel: (name) => commit((p) => ({ ...p, name: sanitizeName(name) || p.name })),
      remove: (ids) => remove(ids),
      openDefinition: (name) => showDefinition(name),
      expand: (nodeId) => {
        commit((p) => expandInstance(p, nodeId));
        setSelection(null);
      },
      togglePeek,
      setDefinitionParams: (name, params, rename) => commit((p) => setDefinitionParams(p, name, params, rename)),
    }),
    [commit, remove, setSelection, showDefinition, togglePeek],
  );

  // ---- definitions (model, subgraphs, objective) ----------------------------------------------------------------------

  const groupSelection = () => {
    const ids = selected.filter((id) => definition.nodes.some((n) => n.id === id));
    if (!ids.length) return;
    const types = Object.fromEntries((report?.edges || []).map((e) => [`${e.src}->${e.dst}`, e.type]));
    let created = null;
    commit((p) => {
      const r = groupIntoSubgraph(p, ids, types);
      created = r;
      return r.pkg;
    });
    if (created?.instance) {
      setSelection(created.instance);
      setToast({ severity: 'success', text: `Grouped ${ids.length} node(s) into subgraph ${created.name}` });
    }
  };

  const openObjective = () => {
    const main = pkg.definitions[mainDefinitionName(pkg)];
    const firstOut = main.outputs[0]?.name;
    const outType = isMain && firstOut ? report?.outputs?.[firstOut] : null;
    if (!pkg.submodels?.objective && isMain && !outType) {
      setToast({ severity: 'warning', text: 'Fix the model first: the loss graph is typed from its output' });
      return;
    }
    commit((p) => addObjective(p, outType));
    setSelected([]);
    setTimeout(showGraph, 50);
  };

  const openDiscriminator = () => {
    const main = pkg.definitions[mainDefinitionName(pkg)];
    const firstOut = main.outputs[0]?.name;
    const outType = isMain && firstOut ? report?.outputs?.[firstOut] : null;
    if (!pkg.submodels?.discriminator && isMain && !outType) {
      setToast({ severity: 'warning', text: 'Fix the model first: the discriminator is typed from its output' });
      return;
    }
    commit((p) => addDiscriminator(p, outType));
    setSelected([]);
    setTimeout(showGraph, 50);
  };

  const autoLayout = () => {
    const sizes = Object.fromEntries(
      Object.entries(measured).filter(([, m]) => m?.width && m?.height).map(([k, m]) => [k, { width: m.width, height: m.height }]),
    );
    elkLayout(definition, sizes)
      .then((positions) => commit((p) => applyPositions(p, positions)))
      .catch(() => commit(tidyLayout))
      .finally(() => setTimeout(showGraph, 50));
  };

  // ---- toolbar actions -----------------------------------------------------------------------------------------------
  const loadPackage = (graphId, newPkg) => {
    load({ graphId, pkg: structuredClone(newPkg), dirty: !graphId });
    setSelection(null);
    setDialog(null);
    navigate(graphId ? `/studio/models/${graphId}` : '/studio/models/new', { replace: true });
    setTimeout(showGraph, 50);
  };

  const openDialog = (which) => {
    setDialog(which);
    setSaved((s) => ({ ...s, loading: true, error: null }));
    apiService
      .listModelGraphs()
      .then((items) => setSaved({ items, loading: false, error: null }))
      .catch((err) => setSaved({ items: [], loading: false, error: errorText(err) }));
  };

  /** Save the working copy; resolves to the saved graph's summary, or null on failure. */
  const save = async () => {
    if (!doc) return null;
    setSaving(true);
    try {
      const result = doc.graphId
        ? await apiService.saveModelGraph(doc.graphId, doc.pkg, baseRevisionRef.current)
        : await apiService.createModelGraph(doc.pkg);
      baseRevisionRef.current = result.revision ?? null;
      setMeta({ graphId: result.id, dirty: false });
      setRevisions(result.revision_count ?? null);
      navigate(`/studio/models/${result.id}`, { replace: true });
      setToast({
        severity: 'success',
        text: result.new_revision ? `Saved ${result.id} (revision ${result.revision_count})` : `Saved ${result.id}`,
      });
      return result;
    } catch (err) {
      const stale = err?.httpStatus === 409;
      setToast({
        severity: 'error',
        text: stale
          ? 'Someone else saved a newer revision of this graph. Reopen it from Open to get their changes before saving again.'
          : `Save failed: ${formatSchemaError(err)}`,
      });
      return null;
    } finally {
      setSaving(false);
    }
  };

  // Save, then open the pipeline builder with a training stage for this graph.
  const train = async () => {
    const result = doc.dirty || !doc.graphId ? await save() : { id: doc.graphId };
    if (!result) return;
    setBuilderPrefill('training', { model_type: 'graph', model_graph: result.id });
    navigate('/dashboard');
  };

  // Save, then download the standalone project (model, plain PyTorch training, self-test; d12 §9).
  const exportProject = async () => {
    const result = doc.dirty || !doc.graphId ? await save() : { id: doc.graphId };
    if (!result) return;
    try {
      const blob = await apiService.exportModelGraphProject(result.id);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${pkg?.name || 'model'}.zip`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      let text = errorText(err);
      if (err instanceof Blob) {
        const body = await err.text();
        try {
          text = JSON.parse(body).detail || body;
        } catch {
          text = body;
        }
      }
      setToast({ severity: 'error', text: `Export failed: ${text}` });
    }
  };

  const runDryRun = () => {
    const runKey = key;
    setDryRunState({ key: runKey, result: null, running: true });
    apiService
      .validateModelGraph(pkg, { dryRun: true })
      .then((r) =>
        setDryRunState({ key: runKey, running: false, result: r.dry_run || { ok: false, error: 'Graph is not valid' } }),
      )
      .catch((err) => setDryRunState({ key: runKey, running: false, result: { ok: false, error: errorText(err) } }));
  };

  // ---- render --------------------------------------------------------------------------------------------------------
  if (loadError) {
    return (
      <Alert
        severity="error"
        action={
          <Button color="inherit" size="small" onClick={() => setReloadTick((t) => t + 1)}>
            Retry
          </Button>
        }
      >
        Could not load the component catalog: {loadError}
      </Alert>
    );
  }
  if (!studioCatalog || !pkg || !definition) {
    return (
      <Box sx={{ display: 'flex', gap: 1, alignItems: 'center', p: 2 }}>
        <CircularProgress size={18} /> <Typography>Loading Model Studio…</Typography>
      </Box>
    );
  }

  // Share…: the link to this graph, for co-editors in the project.
  const share = () => {
    const url = `${window.location.origin}/studio/models/${encodeURIComponent(doc.graphId)}`;
    navigator.clipboard?.writeText(url).then(
      () => setToast({ severity: 'success', text: 'Link to this graph copied' }),
      () => setToast({ severity: 'info', text: url }),
    );
  };
  const summary = report?.summary;
  const errorCount = report?.counts?.errors || 0;
  const safeFixes = (report?.diagnostics || []).map((d) => (d.fixes || []).find((f) => f.safe)).filter(Boolean);
  const validatedAt = reportState.at;
  const validatedAgo = validatedAt ? Math.max(0, Math.round((now - validatedAt) / 1000)) : null;
  // Collaborating or reviewing, the working copy is described as such: its live revision, or when it was validated.
  const subtitle = (collaborating && live.data?.revision_number
    ? ['Model Studio', 'working copy', `rev ${live.data.revision_number}`]
    : panel === 'problems' && validatedAgo !== null
      ? ['Model Studio', 'working copy', validatedAgo < 60 ? `validated ${validatedAgo} s ago` : `validated ${Math.round(validatedAgo / 60)} min ago`]
      : [
        'Model graph',
        doc.graphId ? (revisions ? `revision ${revisions}` : null) : 'not saved',
        doc.dirty ? 'unsaved changes' : 'saved',
      ]).filter(Boolean).join(' · ');

  const focusNode = (id) => {
    setSelection(id);
    const n = nodes.find((x) => x.id === id);
    if (n) flow.setCenter(n.position.x + 90, n.position.y + 30, { zoom: 1, duration: 300 });
  };
  const onFix = (op) => commit((p) => applyFix(p, op, studioCatalog));
  const fixAllSafe = () => commit((p) => safeFixes.reduce((acc, fix) => applyFix(acc, fix.op, studioCatalog), p));
  const viewCtx = {
    pkg, graphId: doc.graphId, catalog: studioCatalog, report, validating, definition, defName, selection,
    onSelect: focusNode, onFix, onLoad: loadPackage, onExport: exportProject, onReplace: (next) => commit(() => next), onOpenDefinition: showDefinition,
    onTrain: isMain && report?.valid ? train : null,
  };
  const menuItem = (label, action, disabled = false) => (
    <MenuItem key={label} dense disabled={disabled} onClick={() => { setMenu(null); action(); }} sx={{ fontSize: 13 }}>{label}</MenuItem>
  );
  const reviewing = panel !== 'inspector';
  const showSide = mode === 'graph';
  const canvas = (
    <Box
      ref={canvasRef}
      sx={{ flex: 1, minHeight: 0, minWidth: 0, bgcolor: 'background.canvas', position: 'relative' }}
      onDragOver={(e) => {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'move';
      }}
      onDrop={onDrop}
      data-testid="model-canvas"
    >
      {!isMain && (
        <Button
          variant="outlined"
          onClick={() => showDefinition(mainDefinitionName(pkg))}
          sx={{ position: 'absolute', left: 12, top: 10, zIndex: 5, fontSize: 12, minHeight: 24, py: 0 }}
        >
          ← {mainDefinitionName(pkg)} · editing {defName}
        </Button>
      )}
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onNodeDragStart={beginGesture}
        onNodeDragStop={endGesture}
        onNodesDelete={(deleted) => remove(deleted.map((n) => n.id))}
        onEdgesDelete={(deleted) => remove([], deleted.map((e) => e.id))}
        onPaneClick={() => setSelection(null)}
        multiSelectionKeyCode={['Control', 'Meta']}
        deleteKeyCode={['Delete', 'Backspace']}
        onInit={() => setTimeout(showGraph, 50)}
        onMouseMove={(e) => sendCursor(flow.screenToFlowPosition({ x: e.clientX, y: e.clientY }))}
        onMouseLeave={() => sendCursor(null)}
        minZoom={0.1}
        forceColorMode="light" // the cards and the canvas take their colours from the app theme; "dark" would paint over them
        proOptions={{ hideAttribution: true }}
      >
        {panel === 'problems' && (
          <Box
            sx={{
              position: 'absolute', left: 16, bottom: 14, zIndex: 5, display: 'flex', gap: '12px', fontSize: 12, color: 'text.secondary',
              bgcolor: 'background.paper', p: '5px 10px', borderRadius: '6px', border: 1, borderColor: 'divider',
            }}
          >
            <span><Box component="b" sx={{ color: 'error.main' }}>✕</Box> Error</span>
            <span><Box component="b" sx={{ color: 'warning.main' }}>▲</Box> Warning</span>
            <span><Box component="b" sx={{ color: 'info.main' }}>i</Box> Info</span>
            <span>Edges show tensor shapes</span>
          </Box>
        )}
        {showPresence && <LiveCursors room={live.data} />}
        <Background variant={BackgroundVariant.Dots} gap={18} size={2} color={theme.palette.graph.dot} bgColor={theme.palette.background.canvas} />
        <GuidesLayer guides={guides} />
        <CanvasZoomControls
          onZoomIn={() => flow.zoomIn({ duration: ZOOM_DURATION_MS })}
          onZoomOut={() => flow.zoomOut({ duration: ZOOM_DURATION_MS })}
          onFit={() => flow.fitView({ ...FIT_VIEW, duration: ZOOM_DURATION_MS })}
        />
      </ReactFlow>
      {showPresence && (
        <LiveNotices
          room={live.data}
          onFollow={(user) => {
            const c = live.data?.participants?.find((p) => p.user.id === user.id)?.cursor;
            if (c) flow.setCenter(c.x, c.y, { zoom: 1, duration: 300 });
          }}
        />
      )}
    </Box>
  );

  if (FullView) {
    return <FullView {...viewCtx} onClose={() => setFullView(null)} onOpenDefinition={(name) => { setFullView(null); showDefinition(name); }} />;
  }

  return (
    <Box sx={{ ...fullBleedSx, height: { xs: 'auto', md: fullBleedSx.height }, flexDirection: { xs: 'column', md: 'row' }, lineHeight: 'inherit', bgcolor: 'background.paper' }}>
      <PageHeading
        title={pkg.name}
        subtitle={subtitle}
        wrap
        beside={
          <SegmentedControl
            variant="track"
            ariaLabel="View"
            value={mode}
            onChange={setMode}
            options={[{ id: 'graph', label: 'Graph' }, { id: 'split', label: 'Split' }, { id: 'code', label: 'Code' }]}
          />
        }
      >
        {mode === 'graph' && !collaborating && errorCount > 0 && (
          <>
            <Box component="span" onClick={() => setPanel('problems')} sx={{ cursor: 'pointer', fontSize: 12, color: 'error.main', display: 'flex', alignItems: 'center', gap: '5px', whiteSpace: 'nowrap' }}>
              <DesignIcon name="errorCircle" size={14} strokeWidth={2.2} />
              {plural(errorCount, 'error')} block training
            </Box>
            {safeFixes.length > 0 && <Button variant="outlined" onClick={fixAllSafe}>Fix All Safe</Button>}
          </>
        )}
        {collaborating && (
          <>
            <LiveStatus room={live.data} />
            <ActionButton icon={ShareOutlined} label="Share…" onClick={share}/>
            <Button variant="contained" onClick={train} disabled={saving || !isMain || !report?.valid} sx={{ px: '14px' }}>Train</Button>
          </>
        )}
        {mode === 'graph' && !collaborating && errorCount === 0 && summary && (
          <Box component="span" sx={{ fontSize: 12, color: 'text.secondary', whiteSpace: 'nowrap' }}>
            {formatCount(summary.parameters)} parameters · {formatBytes(summary.weights_bytes)}
          </Box>
        )}
        {/* Always in the header while editing, in every view (not only in More…): "Saved" when there is nothing to save. */}
        {!collaborating && (
          <Can action="write" what="save a model">
            <Button variant="outlined" onClick={save} disabled={saving || (!doc.dirty && Boolean(doc.graphId))}>
              {saving ? 'Saving…' : !doc.dirty && doc.graphId ? 'Saved' : 'Save'}
            </Button>
          </Can>
        )}
        {mode === 'graph' && !collaborating && errorCount === 0 && (
          <Button variant="outlined" onClick={runDryRun} disabled={dryRunState.running || !report?.valid}>Dry run</Button>
        )}
        {mode === 'graph' && !collaborating && errorCount === 0 && (
          <ActionButton icon={FileDownloadOutlined} label="Export…" onClick={exportProject} disabled={saving || !report?.valid}/>
        )}
        {mode === 'graph' && !collaborating && (
          <Tooltip title={!isMain ? 'Switch to the model to train it' : report?.valid ? 'Save and add a training step for this graph in the pipeline builder' : `Fix the ${plural(errorCount, 'error')} first`}>
            <span>
              <Can action="write" what="add a training step"><Button
                variant="contained"
                onClick={train}
                disabled={saving || !isMain || !report?.valid}
                sx={{ px: '14px', '&.Mui-disabled': { bgcolor: 'primary.fill', color: 'primary.contrastText', opacity: 0.45 } }}
              >
                {errorCount > 0 ? 'Train' : 'Use in Pipeline'}
              </Button></Can>
            </span>
          </Tooltip>
        )}
        {/* Reviewing problems or comments, the toolbar holds only that task's actions (Inspector brings More… back). */}
        {!reviewing && <Button variant="outlined" onClick={(e) => setMenu(e.currentTarget)} aria-haspopup="menu" sx={{ order: 10 }}>More…</Button>}
      </PageHeading>
      <Menu anchorEl={menu} open={Boolean(menu)} onClose={() => setMenu(null)}>
        {menuItem('New model…', () => navigate('/new'))}
        {menuItem('New from template…', () => openDialog('templates'))}
        {menuItem('Open…', () => openDialog('saved'))}
        {menuItem('Import…', () => navigate(doc.graphId ? `/studio/import?graph=${encodeURIComponent(doc.graphId)}` : '/studio/import'))}
        <Divider />
        {VIEWS.map((v) => menuItem(v.label, () => setFullView(v.key), v.needsGraph && !doc.graphId))}
        {menuItem('Problems', () => setPanel('problems'))}
        {menuItem('Comments', () => setPanel('comments'), !doc.graphId)}
        <Divider />
        {menuItem('Group into block', groupSelection, !selected.some((id) => definition.nodes.some((n) => n.id === id)))}
        {menuItem(pkg.submodels?.objective ? 'Edit loss graph' : 'Add loss graph', openObjective)}
        {menuItem(pkg.submodels?.discriminator ? 'Edit discriminator' : 'Add GAN discriminator', openDiscriminator)}
        <Divider />
        {menuItem('Undo', undo, !canUndo)}
        {menuItem('Redo', redo, !canRedo)}
        {menuItem('Tidy layout', autoLayout)}
        {menuItem('Fit view', () => flow.fitView(FIT_VIEW))}
        <Divider />
        {Object.keys(pkg.definitions).map((name) => {
          const role = definitionRole(pkg, name);
          const kind = role === 'model' ? 'model' : role === 'objective' ? 'loss' : role || 'block';
          return menuItem(`Edit ${name} (${kind})${name === defName ? ' ✓' : ''}`, () => showDefinition(name));
        })}
      </Menu>

      {mode === 'graph' && !reviewing && (
        <PaletteSheet label="Add a component…">{(close) => (
        <Box sx={{ flex: '0 0 190px', borderRight: 1, borderColor: 'divider', bgcolor: 'background.inspector', minWidth: 0, minHeight: 0 }}>
          <Palette
            catalog={studioCatalog}
            onAdd={(id) => { close(); addAt(id, centerPosition()); }}
            onAddPort={(kind) => {
              close();
              let created = null;
              commit((p) => {
                const r = addGraphPort(p, kind, centerPosition());
                created = r.id;
                return r.pkg;
              });
              if (created) setSelection(created);
            }}
          />
        </Box>
        )}</PaletteSheet>
      )}

      {mode !== 'code' && (
        <Box sx={{ flex: { xs: 'none', md: mode === 'split' ? '0 0 45%' : '999 1 420px' }, height: { xs: 'calc(var(--page-height) * 0.65)', md: 'auto' }, minHeight: { xs: 360, md: 0 }, minWidth: 0, display: 'flex', flexDirection: 'column', borderRight: 1, borderRightWidth: { xs: 0, md: mode === 'split' ? 1 : 0 }, borderColor: 'divider' }}>
          {canvas}
          {showSide && !reviewing && (
            <BottomPanel
              report={report}
              validating={validating}
              dryRun={{ result: dryRunState.key === key ? dryRunState.result : null, running: dryRunState.running }}
              onSelect={focusNode}
              onFix={onFix}
              onOpen={() => setPanel('problems')}
            />
          )}
        </Box>
      )}
      {mode !== 'graph' && (
        <Box sx={{ flex: { xs: 'none', md: '1 1 0' }, height: { xs: 'calc(var(--page-height) * 0.9)', md: 'auto' }, minWidth: 0, minHeight: { xs: 360, md: 0 } }}>
          <CodeView pkg={pkg} report={report} selection={selection} onReplace={(next) => commit(() => next)} onExport={exportProject} />
        </Box>
      )}

      {showSide && !reviewing && (
        <Box
          sx={{
            // 287 px: the Studio design's 280 px panel as its 188 px fields lay it out.
            flex: { xs: 'none', md: '0 0 287px' }, borderStyle: 'solid', borderWidth: { xs: '1px 0 0', md: '0 0 0 1px' }, borderColor: 'divider', bgcolor: 'background.inspector',
            minHeight: 0, overflowY: 'auto', display: 'flex', flexDirection: 'column', boxSizing: 'border-box',
          }}
        >
          <Inspector
            pkg={pkg}
            definition={definition}
            selection={selection}
            multiple={selected.length > 1 ? selected.length : 0}
            catalog={studioCatalog}
            report={report}
            handlers={handlers}
            openInstances={openInstances}
            targetSchema={isMain ? catalog?.target : null}
            target={target}
            onTarget={setTarget}
          />
        </Box>
      )}
      {/* Reviewing problems or comments: the panel runs the window's full height, its tabs level with the toolbar. */}
      {showSide && reviewing && (
        <InspectorPane
          width={300}
          headerSx={{ px: '14px' }}
          bodySx={{ p: 0, display: 'flex', flexDirection: 'column' }}
          header={
            <SegmentedControl
              variant="track"
              ariaLabel="Panel"
              value={panel}
              onChange={setPanel}
              // Reviewing problems: Inspector | Problems N | Comments; collaborating: Inspector | Comments N | History.
              options={panel === 'problems' ? [
                { id: 'inspector', label: 'Inspector' },
                { id: 'problems', label: `Problems ${(report?.diagnostics || []).length}` },
                { id: 'comments', label: 'Comments', disabled: !doc.graphId },
              ] : [
                { id: 'inspector', label: 'Inspector' },
                { id: 'comments', label: comments.data ? `Comments ${comments.data.open_count}` : 'Comments' },
                { id: 'history', label: 'History' },
              ]}
            />
          }
        >
          {panel === 'problems' && <ValidationPanel {...viewCtx} />}
          {(panel === 'comments' || panel === 'history') && doc.graphId && <CommentsPanel {...viewCtx} view={panel} comments={comments} />}
        </InspectorPane>
      )}

      {dialog && (
        <GraphDialog
          open
          initialTab={dialog}
          templates={templates}
          saved={saved.items}
          savedLoading={saved.loading}
          savedError={saved.error}
          onClose={() => setDialog(null)}
          onTemplate={(t) => loadPackage(null, t.package)}
          onOpen={(id) =>
            apiService
              .getModelGraph(id)
              .then((g) => {
                loadPackage(g.id, g.package);
                baseRevisionRef.current = g.revision ?? null;
                setRevisions(g.revision_count ?? null);
              })
              .catch((err) => setToast({ severity: 'error', text: errorText(err) }))
          }
          onDelete={async (id) => {
            const name = saved.items.find((g) => g.id === id)?.name || id;
            if (!(await confirm({
              title: `Delete ${name}?`,
              message: 'The graph and its revisions are deleted. Recipes bound to it keep their settings but lose the graph.',
              confirmLabel: 'Delete', destructive: true,
            }))) return;
            const result = await runGuardedDelete((force) => apiService.deleteModelGraph(id, force), confirm, `Deleted ${name}.`);
            if (result.severity === 'success') {
              setSaved((s) => ({ ...s, items: s.items.filter((g) => g.id !== id) }));
              if (doc.graphId === id) setMeta({ graphId: null, dirty: true });
            }
            setToast({ severity: result.severity, text: result.text });
          }}
        />
      )}
      {confirmDialog}
      <Snackbar open={Boolean(toast)} autoHideDuration={4000} onClose={() => setToast(null)}>
        {toast ? (
          <Alert severity={toast.severity} onClose={() => setToast(null)} variant="filled">
            {toast.text}
          </Alert>
        ) : (
          <span />
        )}
      </Snackbar>
    </Box>
  );
}

/** FastAPI 422 bodies list the failing fields; show the first one readably. */
function formatSchemaError(err) {
  const detail = err?.detail;
  if (Array.isArray(detail) && detail.length) {
    const first = detail[0];
    const where = (first.loc || []).filter((p) => p !== 'body' && p !== 'package').join('.');
    return `${where}: ${first.msg}`;
  }
  return errorText(err);
}

// The alignment lines of a drag, over the canvas (a child of ReactFlow, so it can read the viewport).
function GuidesLayer({ guides: lines }) {
  return <AlignGuideLines guides={lines} viewport={useViewport()} />;
}

export default function ModelStudio({ graphId }) {
  return (
    <ReactFlowProvider>
      <Studio graphId={graphId} />
    </ReactFlowProvider>
  );
}

/** Model Studio with a sheet over it (the new-model wizard, the import sheet); ?graph= names the graph behind it. */
export function OverStudio({ children }) {
  const [search] = useSearchParams();
  return (
    <>
      <ModelStudio graphId={search.get('graph') || undefined} />
      {children}
    </>
  );
}
