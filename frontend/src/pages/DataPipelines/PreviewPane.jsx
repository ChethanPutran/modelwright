// The sampled preview at one step (POST /data-pipelines/{id}/previews, or the pipeline's cached latest_preview): the
// before/after samples, the schema and the column statistics, in a band under the graph (DataPipeline design).
import { useState } from 'react';
import { Alert, Box, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import SegmentedControl from '../../components/ui/SegmentedControl.jsx';
import ApiImage from '../../components/ui/ApiImage.jsx';
import { ApiAudio } from '../../components/ui/ApiMedia.jsx';
import { previewFileUrl } from './api';

const VIEWS = [{ id: 'samples', label: 'Grid' }, { id: 'table', label: 'Table' }, { id: 'schema', label: 'Schema' }, { id: 'stats', label: 'Stats' }];
const MAX_COLUMNS = 12;
const MAX_CELL = 80;

const cell = (v) => {
  const text = v !== null && typeof v === 'object' ? JSON.stringify(v) : String(v ?? '—');
  return text.length > MAX_CELL ? `${text.slice(0, MAX_CELL)}…` : text;
};

// Every sampled row as a table row: one column per field of the rows (the first MAX_COLUMNS, in order of appearance).
function RowsTable({ samples }) {
  const columns = [];
  samples.forEach((s) => Object.keys(s.fields || {}).forEach((k) => { if (!columns.includes(k)) columns.push(k); }));
  const shown = columns.slice(0, MAX_COLUMNS);
  if (!shown.length) return <Typography sx={{ fontSize: 12, color: 'text.secondary' }}>The sampled rows have no fields to list. Use the grid.</Typography>;
  return (
    <Box sx={{ overflowX: 'auto' }}>
      <Table size="small" aria-label="Sampled rows">
        <TableHead>
          <TableRow>{shown.map((k) => <TableCell key={k}>{k}</TableCell>)}</TableRow>
        </TableHead>
        <TableBody>
          {samples.map((s) => (
            <TableRow key={s.id}>{shown.map((k) => <TableCell key={k} title={String(s.fields?.[k] ?? '')}>{cell(s.fields?.[k])}</TableCell>)}</TableRow>
          ))}
        </TableBody>
      </Table>
      {columns.length > shown.length && <Typography sx={{ fontSize: 12, color: 'text.secondary', mt: '4px' }}>{`${columns.length - shown.length} more column(s) are in the Schema view.`}</Typography>}
    </Box>
  );
}

function Sample({ pipelineId, previewId, sample, fileUrl }) {
  const file = sample.after_file || sample.before_file;
  const image = sample.thumbnail_url || (file ? fileUrl(pipelineId, previewId, file) : null);
  const values = Object.entries(sample.fields || {}).map(([k, v]) => `${k}: ${v}`).join(' · ');
  if (sample.audio_file) {
    // A generated clip: a player and the row's values (label, transcript, voice).
    return (
      <Box title={values} sx={{ width: 220, p: '6px 8px', border: 1, borderColor: 'divider', borderRadius: '6px', fontSize: 12, lineHeight: 1.45, color: 'text.secondary' }}>
        <ApiAudio src={fileUrl(pipelineId, previewId, sample.audio_file)} label={values || sample.id} sx={{ height: 28 }} />
        <Box sx={{ whiteSpace: 'nowrap', textOverflow: 'ellipsis', overflow: 'hidden' }}>{values}</Box>
      </Box>
    );
  }
  if (!image && values) {
    // A row of a table: its first few values as text (the thumbnail tile has nothing to draw).
    const shown = Object.entries(sample.fields || {}).slice(0, 4);
    return (
      <Box title={values} sx={{ width: 190, p: '6px 8px', border: 1, borderColor: 'divider', borderRadius: '6px', fontSize: 12, lineHeight: 1.45, color: 'text.secondary', overflow: 'hidden' }}>
        {shown.map(([k, v]) => <Box key={k} noWrap sx={{ whiteSpace: 'nowrap', textOverflow: 'ellipsis', overflow: 'hidden' }}><b>{k}</b> {String(v ?? '—')}</Box>)}
      </Box>
    );
  }
  return (
    <Box title={values || undefined} sx={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '3px' }}>
      {image && !image.startsWith('data:') ? (
        // An API URL: loaded with the project and auth headers (ISS-0222); a data: URL needs no request.
        <ApiImage src={image} alt={values || sample.id} sx={{ width: 92, height: 70, borderRadius: '6px', objectFit: 'cover' }} />
      ) : (
        <Box
          role="img"
          aria-label={values || sample.id}
          sx={{
            width: 92, height: 70, borderRadius: '6px', bgcolor: image ? 'transparent' : 'action.hover', backgroundSize: 'cover',
            backgroundPosition: 'center', backgroundImage: image ? `url("${image}")` : 'none',
          }}
        />
      )}
      {sample.label && <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>{sample.label}</Typography>}
    </Box>
  );
}

const statText = (s) => {
  if (s.counts) return Object.entries(s.counts).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(' · ');
  return ['min', 'max', 'mean'].filter((k) => typeof s[k] === 'number').map((k) => `${k} ${s[k]}`).join(' · ');
};

// `fileUrl(id, previewId, file)` and `title` let the Generators screen show its previews here too.
export default function PreviewPane({ pipelineId, preview, nodeTitle, problems = [], fileUrl = previewFileUrl, title, sx }) {
  // Rows of a table open as a table; pictures and clips open as a grid.
  const rowsOnly = preview.samples.length > 0 && preview.samples.every((s) => !s.thumbnail_url && !s.before_file && !s.after_file && !s.audio_file && Object.keys(s.fields || {}).length);
  const [view, setView] = useState(rowsOnly ? 'table' : 'samples');
  return (
    <Box component="section" aria-label="Preview" sx={{ flexShrink: 0, maxHeight: '40%', overflowY: 'auto', borderTop: 1, borderColor: 'divider', p: '12px 16px', display: 'flex', flexDirection: 'column', gap: '8px', lineHeight: 'normal', ...sx }}>
      <Box sx={{ display: 'flex', flexWrap: { xs: 'wrap', lg: 'nowrap' }, alignItems: 'center', gap: '10px' }}>
        <Typography component="h2" sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{title || `Preview after "${nodeTitle}"`}</Typography>
        <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>
          {`${preview.samples.length} of ${preview.sampled_rows.toLocaleString()} sampled rows · before → after`}
        </Typography>
        <Box sx={{ flexGrow: 1 }} />
        <SegmentedControl variant="pill" ariaLabel="Preview view" value={view} options={VIEWS} onChange={setView} />
      </Box>
      {problems.map((d, i) => (
        <Alert key={`${d.node_id}-${i}`} severity={d.severity === 'error' ? 'error' : 'warning'} sx={{ py: 0 }}>
          {d.title ? `${d.title}: ${d.message}` : d.message}
        </Alert>
      ))}
      {view === 'samples' && (
        <Box sx={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          {preview.samples.map((s) => <Sample key={s.id} pipelineId={pipelineId} previewId={preview.preview_id} sample={s} fileUrl={fileUrl} />)}
        </Box>
      )}
      {view === 'table' && <RowsTable samples={preview.samples} />}
      {view === 'schema' && (
        <Table size="small" aria-label="Schema">
          <TableHead><TableRow><TableCell>Name</TableCell><TableCell>Role</TableCell><TableCell>Type</TableCell><TableCell>Shape</TableCell></TableRow></TableHead>
          <TableBody>
            {preview.schema.map((f) => (
              <TableRow key={f.name}><TableCell>{f.name}</TableCell><TableCell>{f.role}</TableCell><TableCell>{f.dtype}</TableCell><TableCell>[{f.shape.join(', ')}]</TableCell></TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {view === 'stats' && (
        <Table size="small" aria-label="Column statistics">
          <TableHead><TableRow><TableCell>Column</TableCell><TableCell>Kind</TableCell><TableCell>Values</TableCell><TableCell align="right">Missing</TableCell></TableRow></TableHead>
          <TableBody>
            {preview.stats.map((s) => (
              <TableRow key={s.name}><TableCell>{s.name}</TableCell><TableCell>{s.kind}</TableCell><TableCell>{statText(s)}</TableCell><TableCell align="right">{s.missing ?? '—'}</TableCell></TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Box>
  );
}
