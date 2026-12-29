// Code view (d21 "CodeView"): the generated model.py next to the studio canvas (Split) or alone (Code). Selecting a
// node highlights its code; the code can be edited and sent back with POST /model-studio/code-sync, which returns graph
// changes and custom-code regions. It puts "In sync" and "Export Project…" in the window toolbar.
import { useMemo, useState } from 'react';
import { Alert, Box, Button, CircularProgress, TextField, Typography } from '@mui/material';
import ToolbarActions from '../../../../components/ui/ToolbarActions';
import CodeListing from '../../../../components/ui/CodeListing';
import { MONO_STACK } from '../../../../components/Theme';
import { errorText, useLoad } from './viewUtils.js';
import { generateCode, syncCode } from '../../api.js';

const FILE = 'model.py';
const LAB = { fontSize: 12, color: 'text.secondary' };
const DOT = { display: 'inline-block', width: 7, height: 7, borderRadius: '50%', mr: '5px', verticalAlign: '1px' };

export default function CodeView({ pkg, report, selection, onReplace, onExport }) {
  const [edit, setEdit] = useState(null); // the edited buffer, or null while reading
  const [sync, setSync] = useState({ running: false, result: null, error: null });
  const pkgKey = useMemo(() => JSON.stringify(pkg), [pkg]);
  const code = useLoad(() => generateCode(pkg), report?.valid ? pkgKey : null);

  const generated = code.data?.files?.[FILE] || '';
  const buffer = edit ?? generated;
  const inSync = buffer === generated;
  const result = sync.result;
  const selected = selection;

  const where = code.data?.code_map?.[selected];
  const marks = {};
  (result?.custom_nodes || []).forEach((c) => {
    for (let n = c.start_line; n <= c.end_line; n += 1) marks[n] = 'warning';
  });
  if (where) Object.values(where).forEach((n) => { marks[n] = 'primary'; });

  const apply = () => {
    setSync({ running: true, result: null, error: null });
    syncCode({ package: pkg, definition: null, files: { [FILE]: buffer }, base_content_hash: code.data?.content_hash })
      .then((r) => setSync({ running: false, result: r, error: null }))
      .catch((err) => setSync({ running: false, result: null, error: errorText(err) }));
  };

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', minHeight: 0, height: '100%', bgcolor: 'background.paper' }}>
      <ToolbarActions>
        <Box component="span" sx={{ fontSize: 12, color: 'text.primary', whiteSpace: 'nowrap' }}>
          <Box component="span" sx={{ ...DOT, bgcolor: inSync ? 'success.main' : 'warning.main' }} />
          {inSync ? 'In sync' : 'Edited, not applied'}
        </Box>
        <Button variant="outlined" onClick={onExport} disabled={!report?.valid}>Export Project…</Button>
      </ToolbarActions>
      <Box sx={{ height: 34, flexShrink: 0, boxSizing: 'border-box', borderBottom: 1, borderColor: 'divider', display: 'flex', alignItems: 'center', gap: '10px', px: '14px', fontSize: 12 }}>
        <Typography component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12, fontWeight: 600 }}>{FILE}</Typography>
        <Box component="span" sx={LAB}>
          {[code.data?.torch_version && `PyTorch ${code.data.torch_version}`, 'read-write in generated regions'].filter(Boolean).join(' · ')}
        </Box>
        <Box sx={{ flex: 1 }} />
        {selected && <Box component="span" sx={LAB}>Selected: {selected}{where ? '' : ' (no code of its own)'}</Box>}
        {edit === null ? (
          <Button size="small" variant="text" onClick={() => setEdit(generated)} disabled={!generated} sx={{ fontSize: 12, minHeight: 0, p: 0, minWidth: 0 }}>Edit</Button>
        ) : (
          <>
            <Button size="small" onClick={() => setEdit(null)}>Discard edits</Button>
            <Button size="small" variant="contained" onClick={apply} disabled={inSync || sync.running}>Apply to Graph</Button>
          </>
        )}
      </Box>
      <Box sx={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
        {!report?.valid && <Alert severity="info" sx={{ m: 1.5 }}>Fix the errors in Problems to generate code.</Alert>}
        {code.loading && <Box sx={{ p: 2 }}><CircularProgress size={16} /></Box>}
        {code.error && <Alert severity="error" sx={{ m: 1.5 }}>{code.error}</Alert>}
        {generated && edit === null && (
          <CodeListing look="studio" source={generated} marks={marks} focusLine={where && Math.min(...Object.values(where))} sx={{ flex: 1, height: 'auto', minHeight: 0 }} />
        )}
        {edit !== null && (
          <TextField
            multiline
            fullWidth
            value={edit}
            onChange={(e) => setEdit(e.target.value)}
            slotProps={{ htmlInput: { spellCheck: false, 'aria-label': 'model.py source' } }}
            sx={{ flex: 1, '& .MuiInputBase-root': { height: '100%', alignItems: 'flex-start', fontFamily: MONO_STACK, fontSize: 12, overflow: 'auto', borderRadius: 0 } }}
          />
        )}
        {(result?.custom_nodes || []).map((c) => (
          <Box key={c.node_id} sx={{ m: '4px 14px', p: '8px 12px', borderRadius: '8px', bgcolor: 'graph.noteBg', color: 'graph.noteText', fontSize: 12, lineHeight: 1.45, flexShrink: 0 }}>
            Lines {c.start_line}–{c.end_line} are a <b>custom code</b> block: the {c.reason}, so it appears as one
            {' "'}Custom: {c.name}{'"'} node.
          </Box>
        ))}
      </Box>
      {sync.error && <Alert severity="error" sx={{ m: 1.5 }}>{sync.error}</Alert>}
      {result && (
        <Box sx={{ borderTop: 1, borderColor: 'divider', p: 1.5, display: 'flex', flexDirection: 'column', gap: 1, maxHeight: '30%', overflow: 'auto', flexShrink: 0 }}>
          <Typography sx={{ fontSize: 12, fontWeight: 600 }}>
            {result.in_sync ? 'The code maps to the graph with no changes.' : `${(result.changes || []).length} graph change(s)`}
          </Typography>
          {(result.changes || []).map((c, i) => (
            <Typography key={i} sx={{ display: 'block', fontSize: 12 }}>
              {c.kind} · {c.label}{c.setting ? ` · ${c.setting}` : ''}{c.before || c.after ? `: ${c.before ?? '—'} → ${c.after ?? '—'}` : ''}
            </Typography>
          ))}
          {result.package && Object.keys(result.package).length > 0 && (
            <Box><Button size="small" variant="contained" onClick={() => { onReplace(result.package); setEdit(null); setSync({ running: false, result: null, error: null }); }}>Use These Changes</Button></Box>
          )}
        </Box>
      )}
    </Box>
  );
}
