// Component library (d21 "ComponentLibrary"): the catalog by category with search, plus the project's custom
// components and their editor. Data: GET /model-studio/components and /model-studio/custom-components.
import { useState } from 'react';
import { Alert, Box, Button, CircularProgress, InputBase } from '@mui/material';
import DesignIcon from '../../../../components/ui/DesignIcon';
import InspectorPane from '../../../../components/ui/InspectorPane';
import ViewFrame from '../../../../components/ui/ViewFrame';
import CountedList from '../../../../components/ui/CountedList';
import ListPane from '../../../../components/ui/ListPane';
import { MONO_STACK } from '../../../../components/Theme';
import CustomComponentForm from './CustomComponentForm.jsx';
import { useLoad } from './viewUtils.js';
import { getComponents, listCustomComponents } from '../../api.js';
import Can from '../../../../components/ui/Can.jsx';

const CUSTOM = '$custom'; // the "Custom" source filter (not a catalog category)
const LAB = { fontSize: 12, color: 'text.secondary' };

const portText = (ports) => {
  const shaped = (ports || []).filter((p) => p.shape);
  if (shaped.length === 1) return shaped[0].shape;
  return shaped.map((p) => `${p.name} ${p.shape}`).join(', ');
};
/** "[B, C, H, W] → same", "[B, T, D] → [B, T, D]", or the inputs alone when outputs have no declared shape. */
const signatureOf = (c) => {
  if (c.signature) return c.signature;
  const ins = c.inputs || (c.ports || []).filter((p) => p.direction === 'in');
  const outs = c.outputs || (c.ports || []).filter((p) => p.direction === 'out');
  const a = portText(ins);
  const b = portText(outs);
  if (!b) return a;
  return `${a} → ${a === b ? 'same' : b}`;
};

function ComponentCard({ c, badge, draft, selected, onClick, note }) {
  return (
    <Box
      onClick={onClick}
      sx={{
        border: draft ? 2 : 1, borderStyle: draft ? 'dashed' : 'solid', borderColor: selected || draft ? 'primary.main' : 'divider',
        borderRadius: '10px', p: draft ? '9px 11px' : '10px 12px', display: 'flex', flexDirection: 'column', gap: '4px',
        bgcolor: draft ? 'graph.draftTint' : 'background.paper', cursor: onClick ? 'pointer' : 'default', minWidth: 0,
      }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
        <DesignIcon name={c.ui?.icon || 'components'} size={15} color="primary.main" />
        <Box component="span" sx={{ fontSize: 13, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{c.label || c.name}</Box>
        <Box sx={{ flex: 1 }} />
        {badge && <Box component="span" sx={{ fontSize: 12, p: '1px 6px', borderRadius: '4px', bgcolor: 'graph.softLine', color: 'text.secondary', whiteSpace: 'nowrap' }}>{badge}</Box>}
      </Box>
      <Box component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55, color: 'text.secondary' }}>{signatureOf(c)}</Box>
      {(note || c.summary) && <Box component="span" sx={{ ...LAB, lineHeight: 1.4 }}>{note || c.summary}</Box>}
    </Box>
  );
}

export default function ComponentLibrary({ onClose }) {
  const catalog = useLoad(getComponents, 'components');
  const customs = useLoad(listCustomComponents, 'custom');
  const [category, setCategory] = useState(null);
  const [query, setQuery] = useState('');
  const [editing, setEditing] = useState(null); // {component} or {component: null} for a new one
  const [formKey, setFormKey] = useState(0);

  const categories = catalog.data?.categories || [];
  const components = catalog.data?.components || [];
  const customList = Array.isArray(customs.data) ? customs.data : [];
  // The first category with a draft opens by default (the design shows the draft being written), else the first one.
  const firstDraft = customList.find((c) => c.status === 'draft');
  const current = category || firstDraft?.category || categories[0]?.id;
  const shownEditor = editing || (firstDraft ? { component: firstDraft } : null);
  const q = query.trim().toLowerCase();
  const matches = (c) => !q || [c.label, c.name, c.summary].some((t) => String(t || '').toLowerCase().includes(q));
  const shown = current === CUSTOM ? [] : components.filter((c) => c.category === current && matches(c));
  const shownCustom = customList.filter((c) => (current === CUSTOM || c.category === current) && matches(c));
  const currentLabel = current === CUSTOM ? 'Custom' : categories.find((c) => c.id === current)?.label;
  // The backend names the groups and their order and puts each category in one; categories it does not place go last.
  const groupOrder = [...new Set([...(catalog.data?.groups || []), 'Other'])];
  const groupRank = (c) => { const i = groupOrder.indexOf(c.group || 'Other'); return i < 0 ? groupOrder.length : i; };
  const rows = [
    ...[...categories].sort((a, b) => groupRank(a) - groupRank(b)).map((c) => ({
      id: c.id,
      label: c.label,
      group: c.group || 'Other',
      count: components.filter((x) => x.category === c.id).length + customList.filter((x) => x.category === c.id).length,
    })),
    ...(categories.length ? [{ id: CUSTOM, label: 'Custom', group: 'My components', count: customList.length }] : []),
  ];

  const open = (component) => {
    setEditing({ component });
    setFormKey((k) => k + 1);
  };
  const saved = (c) => {
    customs.setData([...customList.filter((x) => x.id !== c.id), c]);
    open(c);
  };

  return (
    <ViewFrame
      screen
      onClose={onClose}
      title={currentLabel || 'Components'}
      beside={<Box component="span" sx={LAB}>{shown.length + shownCustom.length} components</Box>}
      actions={
        <>
          <InputBase
            placeholder="Search components"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            inputProps={{ 'aria-label': 'Search components' }}
            sx={{ width: 170, height: 26, px: 1, border: 1, borderColor: 'graph.field', borderRadius: '5px', fontSize: 12, bgcolor: 'background.paper', '& input': { p: 0 } }}
          />
          <Can action="write" what="create a component"><Button variant="outlined" onClick={() => open(null)}>+ New Component</Button></Can>
        </>
      }
    >
      <ListPane title="Components" width={260}>
        {catalog.loading && <CircularProgress size={16} sx={{ m: 1 }} />}
        <CountedList items={rows} value={current} onChange={setCategory} />
      </ListPane>

      <Box sx={{ flex: 1, minWidth: 0, overflowY: 'auto' }}>
        <Box sx={{ p: 2, display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(190px, 1fr))', gap: '10px', alignContent: 'start' }}>
          {catalog.error && <Alert severity="error">{catalog.error}</Alert>}
          {customs.error && <Alert severity="error">Custom components: {customs.error}</Alert>}
          {shown.map((c) => <ComponentCard key={c.id} c={c} badge={c.source ? c.source.replace('_', '-') : 'built-in'} />)}
          {shownCustom.map((c) => (
            <ComponentCard
              key={c.id}
              c={c}
              badge={c.status}
              draft={c.status === 'draft'}
              note={c.status === 'draft' ? 'Your component, not registered yet.' : null}
              selected={shownEditor?.component?.id === c.id}
              onClick={() => open(c)}
            />
          ))}
        </Box>
      </Box>

      {shownEditor && (
        // The editor runs the window's full height, its header level with the toolbar (ComponentLibrary design).
        <InspectorPane
          width={320}
          title={shownEditor.component?.status === 'registered' ? shownEditor.component.name : 'New custom component'}
          bodySx={{ p: 0 }}
        >
          <CustomComponentForm
            key={`${formKey}.${shownEditor.component?.id || 'new'}`}
            component={shownEditor.component}
            categories={categories}
            defaultCategory={current === CUSTOM ? categories[0]?.id : current}
            onSaved={saved}
            onDeleted={(id) => {
              customs.setData(customList.filter((x) => x.id !== id));
              setEditing(null);
            }}
          />
        </InspectorPane>
      )}
    </ViewFrame>
  );
}
