// Import a library model into Model Studio (redesign screen "ImportModel"): pick a source, analyse the model without
// its weights, see how much of it stays editable and which weights bind, then import. Sources, analysis and import
// are the backend's (GET /model-studio/import-sources, POST /model-studio/imports/analyses, POST /model-studio/imports).
import { useEffect, useState } from 'react';
import { Alert, Box, Button, ButtonBase, Dialog, InputBase, LinearProgress, Paper, Typography } from '@mui/material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { StatTile } from '../../components/ui';
import SegmentedControl from '../../components/ui/SegmentedControl.jsx';
import LegendItem from '../../components/ui/LegendItem.jsx';
import { formatBytes, formatCount } from '../../utils/format';
import { errorText, runAction } from '../../utils/plannedAction';
import { analyse, getGraph, listSources, startImport } from './api';
import { MONO_STACK } from '../../components/Theme.jsx';
import Can from '../../components/ui/Can.jsx';

const MONO = { fontFamily: MONO_STACK };

// Text with `backticks` around code: the code parts in the monospace font.
const WithCode = ({ text }) => String(text).split('`').map((part, i) => (i % 2
  ? <Box key={part + i} component="span" sx={{ ...MONO, fontSize: 12 }}>{part}</Box>
  : part));

// The design's small switch: a 30 × 18 track with a 14 px knob.
function Toggle({ on, label, onChange }) {
  return (
    <ButtonBase role="switch" aria-checked={on} aria-label={label} onClick={() => onChange(!on)}
      sx={{ width: 30, height: 18, flex: '0 0 30px', borderRadius: '9px', position: 'relative', bgcolor: on ? 'switchOn' : 'control' }}>
      <Box component="span" sx={{ position: 'absolute', left: on ? 14 : 2, top: 2, width: 14, height: 14, borderRadius: '50%', bgcolor: 'common.white' }} />
    </ButtonBase>
  );
}

function Analysis({ result }) {
  const total = result.visual_nodes + result.library_nodes + result.opaque_nodes || 1;
  const parts = [
    { key: 'visual', label: 'Visual', count: result.visual_nodes, color: 'primary.main' },
    { key: 'library', label: 'Library', count: result.library_nodes, color: 'secondary.main' },
    { key: 'opaque', label: 'Not trainable', count: result.opaque_nodes, color: 'home.faint' },
  ];
  // Nodes that are not ordinary components, equal ones (a repeated block) as one line with a count.
  const special = Object.values((result.nodes || []).filter((n) => n.backing !== 'component').reduce((groups, n) => {
    const key = `${n.label} ${n.note}`;
    return { ...groups, [key]: { ...n, count: (groups[key]?.count || 0) + 1 } };
  }, {}));
  return (
    <>
      <Box sx={{ display: 'flex', gap: '10px', '& > *': { flex: '1 1 140px' }, '& .MuiTypography-root': { lineHeight: 'normal' } }}>
        <StatTile dense label="Graph nodes" value={result.graph_nodes} hint={result.structure_note} />
        <StatTile dense label="Pretrained weights" value={`${result.weights_bindable} / ${result.weights_total}`} hint="tensors can be bound" />
        <StatTile dense
          label="Parameters"
          value={formatCount(result.parameters)}
          hint={result.training_bytes_estimate ? `~${formatBytes(result.training_bytes_estimate)} to fine-tune` : undefined}
        />
      </Box>
      <Paper variant="outlined" sx={{ p: '14px 16px', borderRadius: '10px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <Typography sx={{ fontSize: 13, fontWeight: 600, flexGrow: 1, lineHeight: 'normal' }}>How it will look in Model Studio</Typography>
          {parts.map((p) => <LegendItem key={p.key} color={p.color} label={`${p.label} ${p.count}`} labelColor="text.primary" dotSize={7} gap="5px" />)}
        </Box>
        <Box sx={{ display: 'flex', height: 12, gap: '2px', borderRadius: '4px', overflow: 'hidden' }} title={parts.map((p) => `${p.label} ${p.count}`).join(', ')}>
          {parts.filter((p) => p.count).map((p) => <Box key={p.key} sx={{ flex: `${p.count / total} 1 0`, bgcolor: p.color }} />)}
        </Box>
        <Typography
          sx={{
            color: "text.secondary",
            fontSize: 12,
            lineHeight: 1.45
          }}><WithCode text={result.opaque_note} /></Typography>
        {!!special.length && (
          <Box sx={{ maxHeight: 132, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '4px', fontSize: 12 }}>
            {special.map((n) => (
              <Box key={n.id} sx={{ overflowWrap: 'anywhere' }}>
                <Box component="span" sx={{ fontWeight: 600 }}>{n.label}{n.count > 1 ? ` × ${n.count}` : ''}</Box>{' '}
                <Box component="span" sx={{ color: n.backing === 'library' ? 'text.secondary' : 'warning.main' }}>{n.note}</Box>
              </Box>
            ))}
          </Box>
        )}
      </Paper>
      {(!!result.unbound_weights.length || result.head_replacement) && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: 12 }}>
          {!!result.unbound_weights.length && (
            <Box sx={{ display: 'flex', justifyContent: 'space-between', gap: 2 }}>
              <span>Weights not bound</span>
              <Box component="span" sx={{ ...MONO, fontSize: 12, lineHeight: 1.55 }}>{result.unbound_weights.join(', ')}</Box>
            </Box>
          )}
          {result.head_replacement && <Typography variant="caption" sx={{ lineHeight: 'normal' }}>{result.head_replacement}</Typography>}
        </Box>
      )}
    </>
  );
}

export default function ImportModel() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const targetGraphId = params.get('graph');
  // A link can open the sheet on a source and model (?source=huggingface&model=google/vit-base-patch16-224): the model
  // is then analysed right away.
  const [linked] = useState(() => ({ source: params.get('source'), model: params.get('model') || '' }));
  const [sources, setSources] = useState(null);
  const [sourceId, setSourceId] = useState(linked.source);
  const [modelId, setModelId] = useState(linked.model);
  const [trust, setTrust] = useState(false);
  const [graph, setGraph] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);

  useEffect(() => {
    let cancelled = false;
    listSources()
      .then((list) => {
        if (cancelled) return;
        const items = Array.isArray(list) ? list : [];
        setSources(items);
        const linkedSource = items.find((s) => s.id === linked.source && s.enabled);
        setSourceId(linkedSource?.id ?? items.find((s) => s.enabled)?.id ?? items[0]?.id ?? null);
        if (linkedSource && linked.model) {
          analyse({ source: linkedSource.id, model_id: linked.model, file_id: null, trust_remote_code: false, target_graph_id: targetGraphId })
            .then((data) => { if (!cancelled) setResult(data); })
            .catch((e) => { if (!cancelled) setNotice({ severity: 'error', text: errorText(e) }); });
        }
      })
      .catch((e) => { if (!cancelled) { setSources([]); setNotice({ severity: 'error', text: errorText(e) }); } });
    if (targetGraphId) getGraph(targetGraphId).then((g) => { if (!cancelled) setGraph(g); }).catch(() => {});
    return () => { cancelled = true; };
  }, [targetGraphId, linked]);

  const source = sources?.find((s) => s.id === sourceId) || null;
  const close = () => navigate(targetGraphId ? `/studio/models/${encodeURIComponent(targetGraphId)}` : '/studio/models');

  const chooseSource = (id) => { setSourceId(id); setResult(null); setNotice(null); };

  const runAnalysis = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const data = await analyse({ source: sourceId, model_id: modelId.trim() || null, file_id: null, trust_remote_code: trust, target_graph_id: targetGraphId });
      setResult(data);
    } catch (e) {
      setNotice({ severity: 'error', text: errorText(e) });
    } finally {
      setBusy(false);
    }
  };

  const doImport = async () => {
    setBusy(true);
    const outcome = await runAction(() => startImport({ analysis_id: result.analysis_id, trust_remote_code: trust, target_graph_id: targetGraphId, name: null }));
    setBusy(false);
    if (outcome.data) setNotice({ severity: 'success', text: `Import started (job ${outcome.data.job_id}). The graph opens in Model Studio when it is done.` });
    else setNotice(outcome);
  };

  return (
    <Box>
      <Dialog
        open
        onClose={close}
        maxWidth={false}
        sx={{ '& .MuiDialog-container': { alignItems: 'flex-start' } }}
        slotProps={{
          backdrop: { sx: { bgcolor: 'home.scrim' } },
          paper: {
            'aria-label': 'Import model',
            sx: { m: 0, mt: { xs: '16px', sm: '70px' }, maxHeight: { xs: 'calc(100% - 32px)', sm: 'calc(100% - 86px)' }, width: 682, maxWidth: '92%', borderRadius: '14px', border: 1, borderColor: 'line.frame', boxShadow: '0 30px 80px rgba(0,0,0,0.30)', overflow: 'hidden auto', lineHeight: 'normal' },
          },
        }}
      >
        <Box sx={{ p: '16px 20px 12px', display: 'flex', alignItems: 'center', gap: '12px', borderBottom: 1, borderColor: 'divider', flexWrap: 'wrap' }}>
          <Box sx={{ flexGrow: 1 }}>
            <Typography sx={{ fontSize: 15, fontWeight: 700, lineHeight: 'normal' }}>Import model</Typography>
            {graph && <Typography variant="caption">{`Into ${graph.name} · revision ${graph.revision_count ?? graph.revision}`}</Typography>}
          </Box>
          {sources && (
            <SegmentedControl
              variant="pill"
              ariaLabel="Source"
              value={sourceId}
              onChange={chooseSource}
              options={sources.map((s) => ({ id: s.id, label: s.label, disabled: !s.enabled }))}
            />
          )}
        </Box>
        {!sources && <LinearProgress />}
        <Box sx={{ p: '16px 20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
          {source && !source.enabled && source.disabled_reason && <Alert severity="info">{source.disabled_reason}</Alert>}
          {source?.input === 'model_id' && (
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: 12 }}>
              <Typography component="label" htmlFor="import-model-id" sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', lineHeight: 'normal' }}>Model id</Typography>
              <Box sx={{ display: 'flex', gap: '8px' }}>
                <InputBase
                  id="import-model-id"
                  value={modelId}
                  placeholder={source.placeholder || ''}
                  onChange={(e) => setModelId(e.target.value)}
                  inputProps={{ 'aria-label': 'Model id' }}
                  sx={{ flexGrow: 1, height: 28, px: '8px', border: 1, borderColor: 'line.frame', borderRadius: '5px', ...MONO, fontSize: 12, '& input': { p: 0 } }}
                />
                <Can action="write" what="analyse a model"><Button variant="outlined" onClick={runAnalysis} disabled={busy || !source.enabled || !modelId.trim()}>Analyse</Button></Can>
              </Box>
              {result && <Typography variant="caption" sx={{ lineHeight: 'normal' }}>{`${result.model_class} · ${result.note}`}</Typography>}
            </Box>
          )}
          {source?.input === 'file' && (
            <Alert severity="info">Choosing a Python file is not available yet: the upload for this source is not in the API contract.</Alert>
          )}
          {result && <Analysis result={result} />}
          {source?.supports_remote_code && (
            <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: 12 }}>
              <Toggle on={trust} label="Allow remote code" onChange={setTrust} />
              <span>Allow remote code (<Box component="span" sx={{ ...MONO, fontSize: 12, lineHeight: 1.55 }}>trust_remote_code</Box>)</span>
              <Typography variant="caption" sx={{ lineHeight: 'normal' }}>
                {trust ? 'On' : 'Off'}{result?.requires_remote_code && !trust ? ' · this model needs it' : ''}
              </Typography>
            </Box>
          )}
          {source?.sandbox_note && (
            <Box sx={{ p: '9px 12px', borderRadius: '8px', bgcolor: 'background.tint', color: 'info.main', fontSize: 12, lineHeight: 1.45 }}>{source.sandbox_note}</Box>
          )}
        </Box>
        <Box sx={{ display: 'flex', gap: '10px', p: '12px 20px', borderTop: 1, borderColor: 'divider', bgcolor: 'background.inspector', justifyContent: 'flex-end' }}>
          <Button variant="outlined" onClick={close}>Cancel</Button>
          <Can action="write" what="import a model"><Button variant="contained" onClick={doImport} disabled={busy || !result || (result.requires_remote_code && !trust)}>Import</Button></Can>
        </Box>
      </Dialog>
    </Box>
  );
}
