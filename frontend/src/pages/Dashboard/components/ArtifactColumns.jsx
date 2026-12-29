// The artifacts' column view (d21 "Artifacts"): category → artifact → file columns, Finder style, and a preview pane
// with the file's start, what the artifact is, who made it, where it is stored, what uses it and what it was made
// from. The selection lives in the URL (?category=&artifact=&file=), so a link opens the same place.
import { useCallback } from 'react';
import { Alert, Box, Button, Typography } from '@mui/material';
import { useSearchParams } from 'react-router-dom';
import { MONO_STACK } from '../../../components/Theme.jsx';
import { useApiData } from '../../../hooks/useApiData';
import { formatBytes } from '../../../utils/format';
import { getArtifactFilePreview, getArtifactOverview, listArtifactEntries } from './artifactsApi';

const STATUS_COLOR = { running: 'info.main', failed: 'error.main', stopped: 'text.secondary' };

const Column = ({ children, label }) => (
  <Box role="listbox" aria-label={label} sx={{
    flex: '0 0 210px', borderRight: 1, borderColor: 'divider', p: '6px', boxSizing: 'border-box',
    display: 'flex', flexDirection: 'column', gap: '4px', overflowY: 'auto',
  }}>
    {children}
  </Box>
);

// One row of a column. `state`: 'selected' (blue, the focused choice) or 'path' (grey, a choice on the way to it).
const Item = ({ state, onClick, children }) => (
  <Box
    role="option"
    aria-selected={Boolean(state)}
    onClick={onClick}
    sx={{
      display: 'flex', alignItems: 'center', gap: 1, minHeight: 30, px: 1, borderRadius: '5px', fontSize: 12,
      cursor: 'pointer', flexShrink: 0,
      ...(state === 'selected' && { bgcolor: 'primary.fill', color: 'primary.contrastText' }),
      ...(state === 'path' && { bgcolor: 'background.pathSelected' }),
      ...(!state && { '&:hover': { bgcolor: 'action.hover' } }),
    }}
  >
    {children}
  </Box>
);

const Aside = ({ trailing, selected }) => (
  <Box component="span" sx={{ ml: 'auto', fontSize: trailing.size || 12, color: selected ? 'inherit' : trailing.color || 'text.secondary' }}>
    {trailing.text}
  </Box>
);

const fileBadge = (name) => (String(name).split('.').pop() || '').slice(0, 4).toUpperCase();

// A long name wraps inside the panel instead of running out of it.
const Chip = ({ children }) => (
  <Box component="span" title={typeof children === 'string' ? children : undefined}
       sx={{ px: 1, py: '4px', border: 1, borderColor: 'line.control', borderRadius: '6px', bgcolor: 'background.paper', color: 'text.secondary', maxWidth: '100%', minWidth: 0, overflowWrap: 'anywhere' }}>
    {children}
  </Box>
);

function Preview({ uri, file, onDownload, onLineage, onCopy }) {
  const overviewLoader = useCallback(() => getArtifactOverview(uri), [uri]);
  const overview = useApiData(overviewLoader);
  const previewLoader = useCallback(() => (file ? getArtifactFilePreview(uri, file) : Promise.resolve(null)), [uri, file]);
  const preview = useApiData(previewLoader);
  const o = overview.data;
  if (overview.error) return <Alert severity="error">{overview.error}</Alert>;
  if (!o) return null;
  const p = preview.data;
  const rows = [
    ['Kind', o.kind_label],
    ['Produced by', [o.step_label, o.run_number ? `run #${o.run_number}` : null].filter(Boolean).join(' · ')],
    ['Stored', [o.location, o.object_store_copy ? 'copy in object store' : null].filter(Boolean).join(' · ')],
    ['Used by', o.used_by.join(' · ') || '—'],
  ];
  return (
    <>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <Box sx={{
          width: 40, height: 48, border: 1, borderColor: 'line.control', borderRadius: '4px', bgcolor: 'background.paper',
          display: 'flex', alignItems: 'flex-end', justifyContent: 'center', fontSize: 12, fontWeight: 700,
          color: 'text.secondary', pb: '6px', boxSizing: 'border-box', flexShrink: 0,
        }}>
          {p?.name || file ? fileBadge(p?.name || file) : (o.files.length ? 'DIR' : fileBadge(o.name))}
        </Box>
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '2px', minWidth: 0 }}>
          <Typography sx={{ fontSize: 14, fontWeight: 700, lineHeight: 'normal' }} noWrap>{p?.name || file || o.name}</Typography>
          <Box component="span" sx={{ color: 'text.secondary' }}>
            {p ? `${formatBytes(p.size_bytes)} · ${o.name}` : o.name}
          </Box>
        </Box>
      </Box>
      {p?.content && (
        <Box component="pre" sx={{
          m: 0, p: '10px', bgcolor: 'background.paper', border: 1, borderColor: 'divider', borderRadius: '8px',
          fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55, whiteSpace: 'pre-wrap', color: 'home.textStrong',
        }}>
          {p.content}
        </Box>
      )}
      {preview.error && <Alert severity="warning">{preview.error}</Alert>}
      <Box sx={{ display: 'grid', gridTemplateColumns: '96px minmax(0, 1fr)', gap: '6px 10px', overflowWrap: 'anywhere' }}>
        {rows.map(([k, v]) => [
          <Box key={`${k}-k`} component="span" sx={{ color: 'text.secondary' }}>{k}</Box>,
          <span key={`${k}-v`}>{v}</span>,
        ])}
      </Box>
      {o.made_from.length > 0 && (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <Box component="span" sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary' }}>Made from</Box>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '6px', alignItems: 'center', color: 'text.secondary', minWidth: 0 }}>
            {o.made_from.map((name, i) => [
              i > 0 && <span key={`a${name}`}>←</span>,
              <Chip key={name}>{name}</Chip>,
            ])}
          </Box>
        </Box>
      )}
      <Box sx={{ mt: 'auto', display: 'flex', gap: 1, flexWrap: 'wrap', '& .MuiButton-root': { height: 28, fontSize: 12 } }}>
        <Button variant="contained" sx={{ flex: 1 }} disabled={o.location !== 'local'} onClick={() => onDownload(o)}>
          {o.files.length ? 'Download folder' : 'Download'}
        </Button>
        <Button variant="outlined" sx={{ px: '10px' }} onClick={() => onLineage(o.uri)}>Lineage</Button>
        <Button variant="outlined" sx={{ px: '10px' }} onClick={() => onCopy(o.uri)}>Copy Path</Button>
      </Box>
    </>
  );
}

export default function ArtifactColumns({ summary, query, onDownload, onLineage, onCopy }) {
  const [params, setParams] = useSearchParams();
  const categories = summary?.categories || [];
  const category = params.get('category') || categories[0]?.category || null;
  const artifact = params.get('artifact');
  const file = params.get('file');
  const select = (changes) => setParams((prev) => {
    const next = new URLSearchParams(prev);
    Object.entries(changes).forEach(([k, v]) => (v ? next.set(k, v) : next.delete(k)));
    return next;
  });

  const entriesLoader = useCallback(() => (category ? listArtifactEntries(category, query) : Promise.resolve(null)), [category, query]);
  const entries = useApiData(entriesLoader);
  const overviewLoader = useCallback(() => (artifact ? getArtifactOverview(artifact) : Promise.resolve(null)), [artifact]);
  const files = useApiData(overviewLoader).data?.files || [];

  return (
    <Box sx={{ display: 'flex', flexDirection: { xs: 'column', md: 'row' }, flexWrap: 'nowrap', minHeight: '100%', lineHeight: 'normal' }}>
      {/* The columns scroll sideways; the preview stays on their right, or goes below them under `md`. */}
      <Box sx={{ flex: { xs: 'none', md: '1 1 0' }, height: { xs: '45dvh', md: 'auto' }, minWidth: 0, overflowX: 'auto', display: 'flex' }}>
        <Column label="Categories">
          {categories.map((c) => (
            <Item key={c.category} state={c.category === category ? 'selected' : null}
                  onClick={() => select({ category: c.category, artifact: null, file: null })}>
              {c.label}
              <Aside selected={c.category === category} trailing={{ text: c.count, size: 12 }} />
            </Item>
          ))}
        </Column>
        {category && (
          <Column label="Artifacts">
            {entries.error && <Typography variant="caption" sx={{ p: 1 }}>{entries.error}</Typography>}
            {(entries.data || []).map((e) => {
              const state = e.uri === artifact ? (file ? 'path' : 'selected') : null;
              const trailing = e.status !== 'succeeded'
                ? { text: e.status, color: STATUS_COLOR[e.status] }
                : e.tag ? { text: e.tag } : null;
              return (
                <Item key={e.uri} state={state} onClick={() => select({ artifact: e.uri, file: null })}>
                  {e.name}
                  {trailing && <Aside selected={state === 'selected'} trailing={trailing} />}
                </Item>
              );
            })}
          </Column>
        )}
        {artifact && files.length > 0 && (
          <Column label="Files">
            {files.map((f) => (
              <Item key={f.name} state={f.name === file ? 'selected' : null} onClick={() => select({ file: f.name })}>
                {f.name}
              </Item>
            ))}
          </Column>
        )}
      </Box>
      {artifact && (
        <Box component="aside" aria-label="Preview" sx={{
          flex: { xs: 'none', md: '0 0 340px' }, overflowY: 'auto', borderLeft: 1, borderLeftWidth: { xs: 0, md: 1 }, borderTop: 1, borderTopWidth: { xs: 1, md: 0 }, borderColor: 'divider', bgcolor: 'background.inspector', p: 2,
          boxSizing: 'border-box', display: 'flex', flexDirection: 'column', gap: '14px', fontSize: 12,
        }}>
          <Preview key={`${artifact}:${file}`} uri={artifact} file={file} onDownload={onDownload} onLineage={onLineage} onCopy={onCopy} />
        </Box>
      )}
    </Box>
  );
}
