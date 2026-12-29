// Browse a storage connection (S3 or a local folder): open folders, pick files and folders across them, import the
// picks as a dataset. Listings come a page at a time from GET /data-sources/connections/{id}/objects.
import { useState } from 'react';
import { Alert, Box, Button, ButtonBase, Checkbox, LinearProgress } from '@mui/material';
import { DesignIcon } from '../../components/ui';
import Can from '../../components/ui/Can.jsx';
import useApiData, { errorText } from '../../hooks/useApiData';
import { formatBytes, formatTime } from '../../utils/format';
import { browseConnection } from './api';
import StorageImportDialog from './StorageImportDialog';

const COLUMNS = '32px minmax(0, 1fr) 110px 170px';
const small = { height: 24, fontSize: 12, minHeight: 24, minWidth: 0, fontWeight: 400 };

export default function StorageBrowser({ connection }) {
  const [path, setPath] = useState('');
  const [picked, setPicked] = useState({}); // path -> { path, kind }; kept while you open other folders
  const [importing, setImporting] = useState(false);
  const key = `${connection.id}|${path}`;
  const first = useApiData(() => browseConnection(connection.id, { path }), key);
  // Pages after the first, for the folder shown now.
  const [more, setMore] = useState({ key: null, entries: [], cursor: undefined, error: null, loading: false });
  const mine = more.key === key ? more : { entries: [], cursor: undefined, error: null, loading: false };
  const entries = [...(first.data?.entries || []), ...mine.entries];
  const cursor = mine.cursor === undefined ? first.data?.next_cursor : mine.cursor;

  const loadMore = async () => {
    setMore({ ...mine, key, loading: true, error: null });
    try {
      const page = await browseConnection(connection.id, { path, cursor });
      setMore({ key, entries: [...mine.entries, ...page.entries], cursor: page.next_cursor, error: null, loading: false });
    } catch (err) {
      setMore({ ...mine, key, loading: false, error: errorText(err) });
    }
  };

  const toggle = (entry) => setPicked((cur) => {
    const next = { ...cur };
    if (next[entry.path]) delete next[entry.path]; else next[entry.path] = { path: entry.path, kind: entry.kind, size: entry.size_bytes };
    return next;
  });
  const allOnPage = entries.length > 0 && entries.every((e) => picked[e.path]);
  const togglePage = () => setPicked((cur) => {
    const next = { ...cur };
    entries.forEach((e) => { if (allOnPage) delete next[e.path]; else next[e.path] = { path: e.path, kind: e.kind, size: e.size_bytes }; });
    return next;
  });

  const picks = Object.values(picked);
  const knownBytes = picks.reduce((sum, p) => sum + (p.size || 0), 0);
  const parts = path ? path.split('/') : [];

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', minHeight: 0, flexGrow: 1 }}>
      <Box sx={{ p: '10px 20px', display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap', borderBottom: 1, borderColor: 'gridline', fontSize: 13 }}>
        <ButtonBase aria-label="Open the connection's root" onClick={() => setPath('')} sx={{ fontSize: 13, fontWeight: path ? 400 : 600, color: path ? 'primary.dark' : 'text.primary', overflowWrap: 'anywhere', textAlign: 'left' }}>
          {connection.display_uri ?? connection.uri}
        </ButtonBase>
        {parts.map((part, i) => (
          <Box key={parts.slice(0, i + 1).join('/')} sx={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span>/</span>
            <ButtonBase onClick={() => setPath(parts.slice(0, i + 1).join('/'))} sx={{ fontSize: 13, fontWeight: i === parts.length - 1 ? 600 : 400, color: i === parts.length - 1 ? 'text.primary' : 'primary.dark' }}>
              {part}
            </ButtonBase>
          </Box>
        ))}
      </Box>
      {first.loading && <LinearProgress />}
      {first.error && <Alert severity="error" sx={{ m: '12px 20px' }}>{first.error}</Alert>}
      {!first.loading && !first.error && !entries.length && (
        <Box sx={{ p: '14px 20px', fontSize: 12, color: 'text.secondary' }}>This folder is empty.</Box>
      )}
      {entries.length > 0 && (
        <Box role="table" aria-label="Files and folders" sx={{ p: '6px 20px', overflow: 'auto', '& > *': { minWidth: 480 } }}>
          <Box role="row" sx={{ display: 'grid', gridTemplateColumns: COLUMNS, alignItems: 'center', fontSize: 12, fontWeight: 600, color: 'text.secondary', borderBottom: 1, borderColor: 'gridline', py: '4px' }}>
            <Checkbox size="small" checked={allOnPage} onChange={togglePage} sx={{ p: '4px' }} slotProps={{
              input: { 'aria-label': 'Pick everything listed' }
            }} />
            <span>Name</span><span>Size</span><span>Modified</span>
          </Box>
          {entries.map((e) => (
            <Box key={e.path} role="row" sx={{ display: 'grid', gridTemplateColumns: COLUMNS, alignItems: 'center', fontSize: 13, py: '3px', borderBottom: 1, borderColor: 'gridline', bgcolor: picked[e.path] ? 'background.tint' : 'transparent' }}>
              <Checkbox size="small" checked={Boolean(picked[e.path])} onChange={() => toggle(e)} sx={{ p: '4px' }} slotProps={{
                input: { 'aria-label': `Pick ${e.name}` }
              }} />
              <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
                <DesignIcon name={e.kind === 'folder' ? 'folder' : 'page'} size={14} color="text.secondary" />
                {e.kind === 'folder' ? (
                  <ButtonBase onClick={() => setPath(e.path)} sx={{ fontSize: 13, color: 'primary.dark', overflowWrap: 'anywhere', textAlign: 'left' }}>{e.name}</ButtonBase>
                ) : (
                  <Box component="span" sx={{ overflowWrap: 'anywhere' }}>{e.name}</Box>
                )}
              </Box>
              <span>{e.kind === 'file' ? formatBytes(e.size_bytes) : ''}</span>
              <span>{formatTime(e.modified_at)}</span>
            </Box>
          ))}
        </Box>
      )}
      {mine.error && <Alert severity="error" sx={{ m: '8px 20px' }}>{mine.error}</Alert>}
      {cursor && (
        <Box sx={{ p: '8px 20px' }}>
          <Button variant="outlined" sx={small} disabled={mine.loading} onClick={loadMore}>{mine.loading ? 'Loading…' : 'Load more'}</Button>
        </Box>
      )}
      <Box sx={{ flexGrow: 1 }} />
      <Box sx={{ p: '10px 20px', display: 'flex', alignItems: 'center', gap: '10px', borderTop: 1, borderColor: 'gridline', fontSize: 12 }}>
        <span>
          {picks.length ? `${picks.length} picked${knownBytes ? ` · ${formatBytes(knownBytes)} in files (folders are measured when imported)` : ''}` : 'Pick files or folders to import.'}
        </span>
        <Box sx={{ flexGrow: 1 }} />
        {picks.length > 0 && <Button sx={small} onClick={() => setPicked({})}>Clear</Button>}
        <Can action="write" what="import from a connection">
          <Button variant="contained" sx={small} disabled={!picks.length} onClick={() => setImporting(true)}>Import…</Button>
        </Can>
      </Box>
      {importing && <StorageImportDialog connection={connection} picks={picks} onClose={() => setImporting(false)} />}
    </Box>
  );
}
