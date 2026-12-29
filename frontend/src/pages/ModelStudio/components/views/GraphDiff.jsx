// Graph diff (d21 "GraphDiff"): compare two revisions of the graph, or this graph with another one (?other=<graph id>), merged or side by side, with the changed settings,
// size deltas and the runs trained on each revision; restore the older one. Data: GET revisions (+ one revision),
// GET /model-graphs/{id}/diff and /runs, PUT /model-graphs/{id} to restore.
import { useMemo, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, Link, Typography } from '@mui/material';
import { alpha, useTheme } from '@mui/material/styles';
import SegmentedControl from '../../../../components/ui/SegmentedControl';
import ViewFrame from '../../../../components/ui/ViewFrame';
import { MONO_STACK } from '../../../../components/Theme';
import GraphPreview from './GraphPreview.jsx';
import { definitionView } from './graphView.js';
import { errorText, useLoad } from './viewUtils.js';
import { getGraph, getGraphDiff, getGraphRuns, getRevision, getRevisions, listGraphs, saveGraph } from '../../api.js';
import { mainDefinitionName } from '../../mgirOps.js';
import Can from '../../../../components/ui/Can.jsx';

const WORKING = 'working';
const STATUS = {
  added: { tone: 'success', tag: '+ Added', tint: 'graph.addedTint' },
  removed: { tone: 'error', tag: '− Removed', tint: 'graph.removedTint', dashed: true, strike: true, faded: true },
  changed: { tone: 'info', tag: '~ Changed', tint: 'graph.changedTint' },
  unchanged: {},
};
const LAB = { fontSize: 12, color: 'text.secondary' };
const H = { fontSize: 13, fontWeight: 600 };
const CARD = { border: 1, borderColor: 'divider', borderRadius: '10px', p: '14px 16px', display: 'flex', flexDirection: 'column', gap: '10px', minWidth: 0 };
const CARD_W = 150;
const TH = { textAlign: 'left', fontSize: 12, fontWeight: 600, color: 'text.secondary', p: '6px 8px', borderBottom: 1, borderColor: 'divider' };
const TD = { p: '7px 8px', borderBottom: 1, borderColor: 'graph.softLine' };

const millions = (n) => `${(n / 1e6).toFixed(2)} M`;
const gb = (b) => (b / 1024 ** 3).toFixed(1);
const signed = (v, text) => `${v >= 0 ? '+' : '−'}${text}`;
const shortDate = (iso) => (iso ? new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) : '');
const revLabel = (r) => (r ? `rev ${r.number}` : '');

function Side({ title, pkg, catalog, statusOf }) {
  const view = useMemo(() => {
    if (!pkg) return { nodes: [], edges: [] };
    return definitionView(pkg, mainDefinitionName(pkg), { catalog, decorate: (k, n) => { const s = STATUS[statusOf(n?.uid || k)]; return s?.tone ? { tone: s.tone, tag: s.tag, dashed: s.dashed } : null; } });
  }, [pkg, catalog, statusOf]);
  return (
    <Box sx={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', borderRight: 1, borderColor: 'divider' }}>
      <Typography sx={{ fontSize: 12, fontWeight: 600, px: 1.5, py: 0.75, borderBottom: 1, borderColor: 'divider' }}>{title}</Typography>
      <Box sx={{ flex: 1, minHeight: 0 }}><GraphPreview nodes={view.nodes} edges={view.edges} /></Box>
    </Box>
  );
}

/** The Merged view when the diff places every node: cards at their positions, edges between their sides. */
function DiffBoard({ nodes, edges }) {
  const theme = useTheme();
  const at = Object.fromEntries(nodes.map((n) => [n.uid, n.position]));
  const path = (a, b) => {
    const [ax, ay] = at[a];
    const [bx, by] = at[b];
    if (ay === by) return ax < bx ? `M${ax + CARD_W} ${ay + 30} L${bx} ${by + 30}` : `M${ax} ${ay + 30} L${bx + CARD_W} ${by + 30}`;
    const x1 = ax + CARD_W / 2;
    const y1 = ay + 58;
    const x2 = bx + CARD_W / 2;
    const m = (y1 + by) / 2;
    return `M${x1} ${y1} C${x1} ${m} ${x2} ${m} ${x2} ${by}`;
  };
  const stroke = { added: theme.palette.success.main, removed: theme.palette.error.main };
  return (
    <>
      <Box component="svg" aria-hidden="true" sx={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
        {edges.map((e) => {
          const a = e.src.split(':')[0];
          const b = e.dst.split(':')[0];
          if (!at[a] || !at[b]) return null;
          return (
            <path
              key={`${e.src}->${e.dst}`}
              d={path(a, b)}
              fill="none"
              stroke={stroke[e.status] || theme.palette.graph.lineNumber}
              strokeWidth="1.8"
              strokeDasharray={e.status === 'removed' ? '5 4' : undefined}
            />
          );
        })}
      </Box>
      {nodes.map((n) => {
        const s = STATUS[n.status] || {};
        return (
          <Box
            key={n.uid}
            sx={{
              position: 'absolute', left: n.position[0], top: n.position[1], width: CARD_W, boxSizing: 'content-box', borderRadius: '10px', fontSize: 12,
              border: s.tone ? `2px ${s.dashed ? 'dashed' : 'solid'}` : '1px solid', borderColor: s.tone ? `${s.tone}.main` : 'graph.control',
              bgcolor: s.tint || 'background.paper', opacity: s.faded ? 0.85 : 1,
            }}
          >
            <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px', p: '7px 10px', borderBottom: 1, borderColor: 'graph.softLine' }}>
              <Box component="span" sx={{ fontWeight: 600, flexGrow: 1, textDecoration: s.strike ? 'line-through' : 'none' }}>{n.label}</Box>
            </Box>
            <Box sx={{ p: '6px 10px 8px', color: 'text.secondary', lineHeight: 1.4 }}>{n.detail || n.id}</Box>
            {s.tag && (
              <Box
                component="span"
                sx={{ position: 'absolute', top: -10, left: 8, fontSize: 12, fontWeight: 700, color: `${s.tone}.contrastText`, bgcolor: `${s.tone}.main`, p: '1px 6px', borderRadius: '4px' }}
              >
                {s.tag}
              </Box>
            )}
          </Box>
        );
      })}
    </>
  );
}

/** A revision picker drawn like the design's field: "rev 38 · 9 Dec · Asha ▾" over an invisible native select. */
function RevisionPicker({ label, revision, value, onChange, children, ariaLabel }) {
  return (
    <Box
      sx={{
        position: 'relative', height: 26, border: 1, borderColor: 'graph.field', borderRadius: '5px', px: '8px', display: 'flex',
        alignItems: 'center', gap: '6px', fontSize: 12, bgcolor: 'background.paper', whiteSpace: 'nowrap', flexShrink: 0,
      }}
    >
      {label}
      {revision && <Box component="span" sx={LAB}>{`· ${shortDate(revision.created_at)}${revision.author?.name ? ` · ${revision.author.name}` : ''}`}</Box>}
      ▾
      <Box
        component="select"
        aria-label={ariaLabel}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        sx={{ position: 'absolute', inset: 0, opacity: 0, cursor: 'pointer', width: '100%' }}
      >
        {children}
      </Box>
    </Box>
  );
}

export default function GraphDiff({ onClose, pkg, graphId, catalog, onLoad }) {
  const navigate = useNavigate();
  const revisions = useLoad(() => getRevisions(graphId), graphId);
  const revs = useMemo(() => (Array.isArray(revisions.data) ? revisions.data : []), [revisions.data]);
  // The other graph is part of the URL, so a link (Doc Explainer's, say) opens the comparison.
  const [searchParams, setSearchParams] = useSearchParams();
  const otherId = searchParams.get('other') || null;
  const headGraph = otherId || graphId;
  const graphs = useLoad(listGraphs, 'graphs');
  const otherRevisions = useLoad(() => getRevisions(otherId), otherId);
  const [picked, setPicked] = useState({ base: null, head: null });
  const pickGraph = (id) => {
    setPicked({ base: null, head: null });
    setSearchParams(id ? { view: 'diff', other: id } : { view: 'diff' });
  };
  const [layout, setLayout] = useState('merged');
  const [confirm, setConfirm] = useState(false);
  const [notice, setNotice] = useState(null);
  // Latest saved revision against the one before it, as the design opens; the working copy is one of the choices.
  // With another graph: the latest revision of each.
  const headRevs = otherId ? (Array.isArray(otherRevisions.data) ? otherRevisions.data : []) : revs;
  const head = picked.head || headRevs[0]?.hash || WORKING;
  const base = picked.base || (otherId ? null : revs[1]?.hash) || revs[0]?.hash || null;
  const numberOf = (hash, list = revs) => {
    if (hash === WORKING) return 'working copy';
    const i = list.findIndex((r) => r.hash === hash);
    return i < 0 ? String(hash).slice(0, 14) : `rev ${list[i].number ?? list.length - i}`;
  };

  const diff = useLoad(() => getGraphDiff(graphId, base, head, otherId), base && (!otherId || otherRevisions.data) ? `${base}|${headGraph}|${head}` : null);
  const basePkg = useLoad(() => getRevision(graphId, base), base);
  const headPkg = useLoad(
    () => (head === WORKING ? getGraph(headGraph).then((g) => g.package) : getRevision(headGraph, head)),
    head !== WORKING || otherId ? `${headGraph}|${head}` : null,
  );
  const runs = useLoad(() => getGraphRuns(graphId), graphId);
  const otherRuns = useLoad(() => getGraphRuns(otherId), otherId);

  const d = diff.data;
  // The diff names the two revisions it compared (number, date, author); fall back to the picked hashes.
  const baseRev = revLabel(d?.base) || numberOf(base);
  const headRev = head === WORKING ? 'working copy' : revLabel(d?.head) || numberOf(head, headRevs);
  const allGraphs = Array.isArray(graphs.data) ? graphs.data : [];
  const otherName = otherId ? d?.head?.graph?.name || allGraphs.find((g) => g.id === otherId)?.name || otherId : null;
  // Two graphs can both be at rev 1, so their columns and runs carry the graph's name too.
  const baseName = otherId ? `${pkg.name} ${baseRev}` : baseRev;
  const headName = otherId ? `${otherName} ${headRev}` : headRev;
  const byUid = useMemo(() => Object.fromEntries((d?.nodes || []).map((n) => [n.uid, n.status])), [d]);
  const statusOf = useMemo(() => (uid) => byUid[uid], [byUid]);
  const placed = (d?.nodes || []).length > 0 && d.nodes.every((n) => Array.isArray(n.position));
  const merged = useMemo(() => ({
    nodes: (d?.nodes || []).map((n) => {
      const s = STATUS[n.status] || {};
      return { id: n.uid, title: n.label, sub: n.detail || n.id, tone: s.tone, tag: s.tag, dashed: s.dashed, strike: s.strike, faded: s.faded };
    }),
    edges: (d?.edges || []).map((e) => ({
      source: e.src.split(':')[0], target: e.dst.split(':')[0],
      tone: e.status === 'added' ? 'success' : e.status === 'removed' ? 'error' : undefined, dashed: e.status === 'removed',
    })),
  }), [d]);
  const size = d?.size;
  const allRuns = Array.isArray(runs.data) ? runs.data : [];
  const headRuns = otherId ? (Array.isArray(otherRuns.data) ? otherRuns.data : []) : allRuns;
  const runRows = [
    ...allRuns.filter((r) => d?.base && r.revision === d.base.hash).map((r) => ({ ...r, side: baseName })),
    ...headRuns.filter((r) => d?.head && head !== WORKING && r.revision === d.head.hash).map((r) => ({ ...r, side: headName })),
  ];
  const sameSetup = runRows.length > 1 && runRows.every((r) => r.dataset === runRows[0].dataset && r.recipe_hash === runRows[0].recipe_hash);

  const restore = () => {
    setConfirm(false);
    saveGraph(graphId, basePkg.data)
      .then((g) => onLoad(g.id || graphId, basePkg.data))
      .catch((err) => setNotice(errorText(err)));
  };

  const optionsOf = (list) => list.map((r, i) => <option key={r.hash} value={r.hash}>rev {r.number ?? list.length - i}{r.author?.name ? ` · ${r.author.name}` : ''}</option>);
  const loadError = diff.error || revisions.error || otherRevisions.error || graphs.error || notice;
  const counts = d?.counts || {};
  const sizeRows = size
    ? [
      ['Parameters', `${millions(size.parameters_before)} → ${millions(size.parameters_after)}`, signed(size.parameters_after - size.parameters_before, millions(Math.abs(size.parameters_after - size.parameters_before))), 'warning.main'],
      ...(size.training_bytes_before != null && size.training_bytes_after != null
        ? [[
          `Est. peak memory${size.batch_example ? `, batch ${size.batch_example}` : ''}`,
          `${gb(size.training_bytes_before)} → ${gb(size.training_bytes_after)} GB`,
          `${signed(size.training_bytes_after - size.training_bytes_before, gb(Math.abs(size.training_bytes_after - size.training_bytes_before)))} GB`,
          'warning.main',
        ]]
        : []),
      ['Nodes', `${size.nodes_before} → ${size.nodes_after}`, `+${counts.added ?? 0} −${counts.removed ?? 0}`, 'text.secondary'],
    ]
    : [];
  return (
    <ViewFrame
      screen
      onClose={onClose}
      title={otherId ? `${pkg.name} · compare with ${otherName}` : `${pkg.name} · compare revisions`}
      subtitle="Model Studio · graph diff"
      actions={
        <>
          <RevisionPicker ariaLabel="Base revision" label={baseRev} revision={d?.base} value={base || ''} onChange={(v) => setPicked({ ...picked, base: v })}>
            {optionsOf(revs)}
          </RevisionPicker>
          <Box component="span" sx={LAB}>→</Box>
          <RevisionPicker ariaLabel="Head revision" label={headRev} revision={head === WORKING ? null : d?.head} value={head} onChange={(v) => setPicked({ ...picked, head: v })}>
            <option value={WORKING}>Working copy</option>
            {optionsOf(headRevs)}
          </RevisionPicker>
          <SegmentedControl variant="track" ariaLabel="Diff layout" value={layout} onChange={setLayout} options={[{ id: 'merged', label: 'Merged' }, { id: 'side', label: 'Side by side' }]} />
          {!otherId && <Can action="write" what="restore a revision"><Button variant="outlined" sx={{ whiteSpace: 'nowrap', flexShrink: 0 }} disabled={!basePkg.data} onClick={() => setConfirm(true)}>{`Restore ${baseRev}…`}</Button></Can>}
          <Button variant="contained" sx={{ px: '14px', whiteSpace: 'nowrap', flexShrink: 0 }} disabled={runRows.length < 2} onClick={() => navigate('/dashboard?tab=runs')}>Compare Runs Trained on These</Button>
        </>
      }
    >
      <Box sx={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', overflow: 'auto' }}>
        {loadError && <Alert severity="error" sx={{ borderRadius: 0 }}>{loadError}</Alert>}
        {!revisions.loading && !revs.length && <Alert severity="info" sx={{ borderRadius: 0 }}>Save the graph to create a revision to compare against.</Alert>}
        <Box
          sx={{
            position: 'relative', height: 331, flexShrink: 0, display: 'flex', overflow: 'hidden', bgcolor: 'background.canvas', borderBottom: 1, borderColor: 'divider',
            backgroundImage: (t) => `radial-gradient(${t.palette.graph.diffDot} 1px, transparent 1px)`, backgroundSize: '18px 18px',
          }}
        >
          {layout === 'merged' && placed && <DiffBoard nodes={d.nodes} edges={d.edges || []} />}
          {layout === 'merged' && !placed && <Box sx={{ flex: 1 }}><GraphPreview nodes={merged.nodes} edges={merged.edges} /></Box>}
          {layout === 'side' && (
            <>
              <Side title={baseName} pkg={basePkg.data} catalog={catalog} statusOf={statusOf} />
              <Side title={headName} pkg={head === WORKING && !otherId ? pkg : headPkg.data} catalog={catalog} statusOf={statusOf} />
            </>
          )}
          <Box sx={{ position: 'absolute', right: 14, top: 12, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <RevisionPicker ariaLabel="Graph to compare with" label={`Compare with ${otherName || 'this graph'}`} value={otherId || ''} onChange={pickGraph}>
              <option value="">This graph</option>
              {allGraphs.filter((g) => g.id !== graphId).map((g) => <option key={g.id} value={g.id}>{g.name}</option>)}
            </RevisionPicker>
            {d?.counts && (
              <Box
                sx={{
                  display: 'flex', gap: '12px', fontSize: 12, p: '5px 10px', borderRadius: '6px',
                  border: 1, borderColor: 'divider', bgcolor: (t) => alpha(t.palette.background.paper, 0.94),
                }}
              >
                <Box component="span" sx={{ color: 'success.main', fontWeight: 600 }}>{`+ Added ${counts.added ?? 0}`}</Box>
                <Box component="span" sx={{ color: 'error.main', fontWeight: 600 }}>{`− Removed ${counts.removed ?? 0}`}</Box>
                <Box component="span" sx={{ color: 'info.main', fontWeight: 600 }}>{`~ Changed ${counts.changed ?? 0}`}</Box>
                <Box component="span" sx={{ color: 'text.secondary' }}>{`Unchanged ${counts.unchanged ?? 0}`}</Box>
              </Box>
            )}
          </Box>
        </Box>
        <Box sx={{ p: '16px 20px', display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', lg: 'minmax(0, 1.6fr) minmax(0, 1fr)' }, gap: '14px', alignItems: 'start' }}>
          <Box sx={{ ...CARD, pb: '6px', overflowX: 'auto' }}>
            <Box component="span" sx={H}>Changed settings</Box>
            <Box component="table" sx={{ borderCollapse: 'collapse', width: '100%', fontSize: 12 }}>
              <thead>
                <tr>
                  {['Change', 'Node', 'Setting', baseName, headName].map((h, i) => <Box component="th" key={i} sx={TH}>{h}</Box>)}
                </tr>
              </thead>
              <tbody>
                {(d?.changes || []).map((c, i) => (
                  <tr key={i}>
                    <Box component="td" sx={{ ...TD, color: `${STATUS[c.kind]?.tone}.main`, fontWeight: 600, whiteSpace: 'nowrap' }}>{STATUS[c.kind]?.tag}</Box>
                    <Box component="td" sx={TD}>{c.label}</Box>
                    <Box component="td" sx={{ ...TD, fontFamily: MONO_STACK, lineHeight: 1.55 }}>{c.setting || 'node'}</Box>
                    <Box component="td" sx={{ ...TD, color: 'text.secondary' }}>{c.before ?? '—'}</Box>
                    <Box component="td" sx={TD}>{c.after ?? '—'}</Box>
                  </tr>
                ))}
              </tbody>
            </Box>
          </Box>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <Box sx={CARD}>
              <Box component="span" sx={H}>Size</Box>
              <Box sx={{ display: 'grid', gridTemplateColumns: '1fr auto auto', gap: '6px 14px', fontSize: 12, fontVariantNumeric: 'tabular-nums' }}>
                {sizeRows.map(([k, v, dv, colour]) => (
                  <Box key={k} sx={{ display: 'contents' }}>
                    <Box component="span" sx={LAB}>{k}</Box>
                    <span>{v}</span>
                    <Box component="span" sx={{ color: colour }}>{dv}</Box>
                  </Box>
                ))}
              </Box>
            </Box>
            <Box sx={CARD}>
              <Box component="span" sx={H}>Runs trained on each revision</Box>
              {!runRows.length && <Box component="span" sx={LAB}>No runs trained these revisions yet.</Box>}
              {runRows.map((r) => (
                <Box key={`${r.side}-${r.execution_id}`} sx={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: 12 }}>
                  <Box component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55, p: '1px 6px', borderRadius: '4px', bgcolor: 'graph.softLine' }}>{r.side}</Box>
                  <Link component="button" underline="none" onClick={() => navigate('/dashboard?tab=runs')} sx={{ fontSize: 12, color: 'primary.dark' }}>{r.name}</Link>
                  <Box sx={{ flexGrow: 1 }} />
                  <span>
                    {Object.entries(r.metrics || {}).map(([k, v]) => <span key={k}>{`${k.replace(/_/g, ' ')} `}<b>{typeof v === 'number' ? v.toFixed(3) : v}</b></span>)}
                  </span>
                </Box>
              ))}
              {sameSetup && <Box component="span" sx={LAB}>Same dataset version and recipe, so the difference comes from the graph.</Box>}
            </Box>
          </Box>
        </Box>
      </Box>
      <Dialog open={confirm} onClose={() => setConfirm(false)}>
        <DialogTitle>Restore {baseRev}?</DialogTitle>
        <DialogContent>
          <Typography variant="body2">The graph is saved with the package of {baseRev} as a new revision. Unsaved changes of the working copy are replaced.</Typography>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirm(false)}>Cancel</Button>
          <Button variant="contained" onClick={restore}>Restore</Button>
        </DialogActions>
      </Dialog>
    </ViewFrame>
  );
}
