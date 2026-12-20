// Package overview (d21 "PackageOverview"): the submodels of the package as cards on a canvas, the contract between
// them, the dataset that feeds them and the read-only training side. Data: the package, POST /model-studio/validate per
// submodel definition, GET /datasets (+ details) and the training stage of GET /pipelines/stages.
import { useMemo, useState } from 'react';
import { Link as RouterLink } from 'react-router-dom';
import { Box, Button, Link } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { DesignIcon, SegmentedControl } from '../../../../components/ui';
import ViewFrame from '../../../../components/ui/ViewFrame';
import { MONO_STACK } from '../../../../components/Theme';
import { formatBytes } from '../../../../utils/format';
import { typeText } from './graphView.js';
import { formatCount, plural, useLoad } from './viewUtils.js';
import { getDatasets, getStages, validatePackage } from '../../api.js';
import { apiService } from '../../../../services/api.jsx';
import Can from '../../../../components/ui/Can.jsx';

const TRAINING_STAGE = 'training';
const CARD_W = 260;
const LAB = { fontSize: 11, color: 'text.secondary' };
const MONO = { fontFamily: MONO_STACK, fontSize: 11 };
const DOT = { display: 'inline-block', width: 7, height: 7, borderRadius: '50%', mr: '5px', verticalAlign: '1px' };
const CANVAS = {
  flex: 1, position: 'relative', overflow: 'auto', bgcolor: 'background.canvas',
  backgroundImage: (t) => `radial-gradient(${t.palette.graph.dot} 1px, transparent 1px)`, backgroundSize: '18px 18px',
};

function Card({ x, y, title, tag, color, rows }) {
  return (
    <Box
      sx={{
        position: 'absolute', left: x, top: y, width: CARD_W, border: 1, borderColor: 'divider', borderRadius: '12px',
        bgcolor: 'background.paper', boxShadow: '0 1px 3px rgba(0,0,0,0.08)', overflow: 'hidden',
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, p: '10px 14px', borderBottom: 1, borderColor: 'graph.softLine' }}>
        <Box sx={{ width: 9, height: 9, borderRadius: '2px', bgcolor: color }} />
        <Box component="span" sx={{ fontSize: 13, fontWeight: 600 }}>{title}</Box>
        <Box sx={{ flex: 1 }} />
        <Box component="span" sx={LAB}>{tag}</Box>
      </Box>
      <Box sx={{ p: '10px 14px', display: 'flex', flexDirection: 'column', gap: '6px', fontSize: 12 }}>
        {rows.map(([k, v]) => (
          <Box key={k} sx={{ display: 'flex', justifyContent: 'space-between', gap: '10px' }}>
            <Box component="span" sx={LAB}>{k}</Box>
            <Box component="span" sx={{ ...MONO, textAlign: 'right', minWidth: 0 }}>{v}</Box>
          </Box>
        ))}
      </Box>
    </Box>
  );
}

/** "Conv2d × 4 · ReLU" from the node labels of a definition (client-side summary, d21). */
const blocksOf = (def, catalog) => {
  const counts = new Map();
  (def?.nodes || []).forEach((n) => {
    const label = catalog?.byId?.[n.op]?.label || n.op;
    counts.set(label, (counts.get(label) || 0) + 1);
  });
  return [...counts].map(([l, c]) => (c > 1 ? `${l} × ${c}` : l)).join(' · ') || '—';
};

/** "float32 [B, 128]" */
const typed = (t) => (t?.shape ? `${t.dtype} [${t.shape.join(', ')}]` : typeText(t));
/** "B×3×64×64" */
const dims = (t) => (t?.shape ? t.shape.join('×') : typeText(t));
const compatibleOf = (list) => {
  const out = Object.values(list?.[0]?.outputs || {})[0];
  const inp = Object.values(list?.[1]?.inputs || {})[0];
  return Boolean(out && inp && dims(out) === dims(inp));
};
const ports = (map) => Object.entries(map || {}).map(([k, t]) => `${k}: ${typed(t)}`).join(', ') || '—';

/** Fields of a stage that apply to graph models, with their default values (read-only). */
const graphFields = (stage) =>
  [...(stage?.fields || []), ...(stage?.advancedFields || [])].filter(
    (f) => f.key !== 'model_type' && (!f.showWhen?.model_type || f.showWhen.model_type.includes('graph')) && f.default !== undefined && f.default !== null && f.default !== '',
  );

export default function PackageOverview({ onClose, pkg, catalog, onOpenDefinition, onTrain }) {
  const theme = useTheme();
  // The model (the generator of a GAN) first: its output is the contract the next submodel reads.
  const roles = Object.entries(pkg.submodels || {}).sort(([a], [b]) => (a === 'model' ? -1 : b === 'model' ? 1 : 0));
  const pkgKey = useMemo(() => JSON.stringify(pkg), [pkg]);
  const reports = useLoad(
    () => Promise.all(roles.map(([, sub]) => validatePackage(pkg, { definition: sub.definition }).catch(() => null))),
    pkgKey,
  );
  const datasets = useLoad(getDatasets, 'datasets');
  const stages = useLoad(getStages, 'stages');
  const [picked, setPicked] = useState('');
  const list = Array.isArray(datasets.data) ? datasets.data : datasets.data?.datasets || [];
  const datasetId = picked || list[0]?.id || '';
  const details = useLoad(() => apiService.request(`/datasets/${encodeURIComponent(datasetId)}/details`), datasetId || null);

  const stage = (stages.data?.stages || []).find((s) => s.id === TRAINING_STAGE);
  const errors = (reports.data || []).reduce((n, r) => n + (r?.counts?.errors || 0), 0);
  const allValid = reports.data && errors === 0;
  const contractsOk = allValid && (roles.length < 2 || compatibleOf(reports.data));
  const dataset = list.find((d) => d.id === datasetId);
  const gan = Boolean(pkg.submodels?.discriminator);
  // In a GAN package the model is the generator.
  const roleName = (role) => (gan && role === 'model' ? 'generator' : role);
  const program = pkg.submodels?.discriminator ? 'GAN program' : pkg.submodels?.objective ? 'loss graph' : 'training program';

  // Submodels side by side (generator, then discriminator); the first one's output is the second one's contract.
  const xs = roles.map((_, i) => 80 + i * 520);
  const first = reports.data?.[0];
  const firstOut = Object.entries(first?.outputs || {})[0];
  const secondIn = Object.entries(reports.data?.[1]?.inputs || {})[0];
  const compatible = firstOut && secondIn && dims(firstOut[1]) === dims(secondIn[1]);
  const firstIn = Object.keys(first?.inputs || {})[0];
  const green = theme.palette.success.main;
  const grey = theme.palette.graph.edge;
  const line = theme.palette.graph.control;

  return (
    <ViewFrame
      screen
      onClose={onClose}
      title={`Package overview · ${pkg.name}`}
      subtitle={`${plural(roles.length, 'submodel')} · ${gan ? 'GAN training program' : pkg.submodels?.objective ? 'custom loss graph' : 'standard training'}`}
      actions={
        <>
          <SegmentedControl
            variant="track"
            ariaLabel="Submodel"
            value="overview"
            onChange={(v) => v !== 'overview' && onOpenDefinition(v)}
            options={[{ id: 'overview', label: 'Overview' }, ...roles.map(([role, sub]) => ({ id: sub.definition, label: roleName(role) }))]}
          />
          {reports.data && (
            <Box component="span" sx={{ fontSize: 12, whiteSpace: 'nowrap' }}>
              <Box component="span" sx={{ ...DOT, bgcolor: contractsOk ? 'success.main' : 'error.main' }} />
              {contractsOk ? 'Contracts OK' : errors ? plural(errors, 'error') : 'Contracts differ'}
            </Box>
          )}
          {onTrain && <Can action="write" what="add a training step"><Button variant="contained" onClick={onTrain} disabled={!allValid} sx={{ px: '14px' }}>Train</Button></Can>}
        </>
      }
    >
      <Box sx={CANVAS}>
        <Box sx={{ position: 'relative', minWidth: 900, minHeight: 760 }}>
          <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }} aria-hidden="true">
            <defs>
              <marker id="po-ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill={green} /></marker>
              <marker id="po-an" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill={grey} /></marker>
            </defs>
            {roles.length > 1 && <path d="M340 190 L 600 190" stroke={compatible ? green : theme.palette.error.main} strokeWidth="2" strokeDasharray="6 4" fill="none" markerEnd="url(#po-ag)" />}
            {dataset && <path d={`M340 440 C 470 440 470 230 ${roles.length > 1 ? 600 : 80} 230`} stroke={grey} strokeWidth="1.6" fill="none" markerEnd="url(#po-an)" />}
            {dataset && <line x1="230" y1="560" x2="230" y2="610" stroke={line} strokeWidth="1.4" strokeDasharray="3 3" />}
            {roles.length > 1 && <line x1="700" y1="320" x2="700" y2="610" stroke={line} strokeWidth="1.4" strokeDasharray="3 3" />}
          </svg>
          {roles.length > 1 && firstOut && (
            <Box sx={{ position: 'absolute', left: 360, top: 150, width: 220, textAlign: 'center', fontSize: 11, color: compatible ? 'success.main' : 'error.main', lineHeight: 1.4 }}>
              <Box component="span" sx={{ ...MONO, fontWeight: 600 }}>{`${gan ? `G(${firstIn})` : firstOut[0]}: ${dims(firstOut[1])}`}</Box>
              <br />
              contract from the {program} · {compatible ? 'compatible' : 'incompatible'}
            </Box>
          )}
          {dataset && secondIn && (
            <Box sx={{ ...MONO, position: 'absolute', left: 380, top: 330, color: 'text.secondary', bgcolor: 'background.canvas', px: '4px' }}>
              {`${secondIn[0]}: ${dims(secondIn[1])}`}
            </Box>
          )}
          {roles.map(([role, sub], i) => {
            const r = reports.data?.[i];
            return (
              <Card
                key={role}
                x={xs[i]}
                y={120}
                title={roleName(role)}
                tag="submodel"
                color={role === 'objective' ? 'warning.main' : 'primary.main'}
                rows={[
                  ['in', r ? ports(r.inputs) : '…'],
                  ['out', r ? ports(r.outputs) : '…'],
                  ['blocks', blocksOf(pkg.definitions[sub.definition], catalog)],
                  ['params', r?.summary ? formatCount(r.summary.parameters) : '…'],
                ]}
              />
            );
          })}
          {dataset && (
            <Card
              x={80}
              y={400}
              title={dataset.name || dataset.id}
              tag="dataset"
              color="secondary.main"
              rows={[
                ['dataset', (
                  <Box
                    key="pick"
                    component="select"
                    value={datasetId}
                    onChange={(e) => setPicked(e.target.value)}
                    aria-label="Dataset"
                    sx={{ ...MONO, border: 0, bgcolor: 'transparent', color: 'text.primary', textAlign: 'right', p: 0 }}
                  >
                    {list.map((d) => <option key={d.id} value={d.id}>{d.name || d.id}</option>)}
                  </Box>
                )],
                ['kind', dataset.kind || '—'],
                ...(details.data?.exists ? [['files', String(details.data.file_count ?? '—')], ['size', formatBytes(details.data.size_bytes)]] : []),
              ]}
            />
          )}
          {!dataset && !datasets.loading && (
            <Box sx={{ position: 'absolute', left: 80, top: 400, fontSize: 12, color: 'text.secondary' }}>
              No datasets in this project. <Link component={RouterLink} to="/datasets" underline="none">Add one</Link>
            </Box>
          )}
          <Box
            sx={{
              position: 'absolute', left: 80, top: 610, width: 800, boxSizing: 'border-box', border: '1px dashed', borderColor: 'graph.lineNumber',
              borderRadius: '12px', bgcolor: 'background.inspector', p: '12px 16px', display: 'flex', flexDirection: 'column', gap: 1,
            }}
          >
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <DesignIcon name="lock" size={14} strokeWidth={2} color="text.secondary" />
              <Box component="span" sx={{ fontSize: 13, fontWeight: 600 }}>Training side · {gan ? 'GAN program' : stage?.name || 'Training'}</Box>
              <Box component="span" sx={LAB}>not editable here</Box>
              <Box sx={{ flex: 1 }} />
              <Link component={RouterLink} to="/recipes" underline="none" sx={{ fontSize: 12, color: 'primary.dark' }}>Edit in Training Studio</Link>
            </Box>
            <Box sx={{ display: 'flex', gap: 3, rowGap: '6px', flexWrap: 'wrap', fontSize: 12 }}>
              {graphFields(stage).map((f) => (
                <span key={f.key}>
                  <Box component="span" sx={LAB}>{f.label}</Box>{' '}
                  {(f.options || []).find((o) => (o.value ?? o) === f.default)?.label ?? String(f.default)}
                </span>
              ))}
            </Box>
          </Box>
        </Box>
      </Box>
    </ViewFrame>
  );
}
