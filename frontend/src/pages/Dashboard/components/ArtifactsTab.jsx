// Everything the project's runs produced: datasets, tokenizers, models, predictions, reports and endpoints.
import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Alert, Box, Chip, CircularProgress, IconButton, InputAdornment,
  Stack, Table, TableBody, TableCell, TableHead, TableRow, TextField, Tooltip, Typography,
} from '@mui/material';
import {
  AccountTree as LineageIcon,
  ContentCopy as CopyIcon,
  Download as DownloadIcon,
  OpenInNew as OpenIcon,
  Refresh as RefreshIcon,
  Search as SearchIcon,
} from '@mui/icons-material';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { apiService } from '../../../services/api';
import { useApiData } from '../../../hooks/useApiData';
import { saveBlob } from '../../../utils/download';
import { getArtifactSummary } from './artifactsApi';
import ArtifactColumns from './ArtifactColumns';
import { DesignIcon, PageHeading, SegmentedControl, ToolbarSearch } from '../../../components/ui';
import { makerNames } from '../../../utils/artifactName';
import { formatTime } from '../../../utils/format';

const CATEGORY_COLOR = {
  data: 'info', tokenizer: 'secondary', model: 'primary', predictions: 'success', report: 'default',
  endpoint: 'warning', model_graph: 'primary', checkpoint: 'default',
};

// The Lineage screen for an artifact (the design opens it in place of a dialog).
const lineageHref = (uri) => `/lineage?${new URLSearchParams({ uri })}`;

const baseName = (uri) => {
  const trimmed = uri.replace(/[\\/]+$/, '');
  return trimmed.split(/[\\/]/).pop() || uri;
};

// Run outputs are numbered folders (data/processed/3); the parent says what the number is.
const displayName = (uri) => {
  if (/^[a-z]+:\/\//i.test(uri) && !uri.startsWith('s3://')) return uri.replace(/^[a-z]+:\/\//i, '');
  const parts = uri.replace(/[\\/]+$/, '').split(/[\\/]/).filter(Boolean);
  return parts.slice(-2).join('/') || uri;
};

const errorMessage = async (err) => {
  const data = err?.response?.data ?? err;
  if (data instanceof Blob) {
    const body = await data.text();
    try {
      return JSON.parse(body).detail || body;
    } catch {
      return body;
    }
  }
  return data?.detail || err?.message || String(err);
};

// The list view: every artifact in one table, filtered by category chips and the search (`query` when the toolbar
// owns the search field).
const ArtifactListView = ({ query: toolbarQuery }) => {
  const [artifacts, setArtifacts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [category, setCategory] = useState('all');
  const [ownQuery, setQuery] = useState('');
  const query = toolbarQuery ?? ownQuery;
  const navigate = useNavigate();
  const [notice, setNotice] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const data = await apiService.listArtifacts();
      setArtifacts(data?.artifacts || []);
      setError(null);
    } catch (err) {
      setError(await errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const counts = useMemo(() => {
    const c = {};
    artifacts.forEach((a) => { c[a.category] = (c[a.category] || 0) + 1; });
    return c;
  }, [artifacts]);
  // A run's output folder is named by an id: the list calls it after the step and run that made it.
  const names = useMemo(() => makerNames(artifacts), [artifacts]);
  // Category display names come with the artifacts (category_label).
  const categoryLabel = useMemo(() => {
    const labels = {};
    artifacts.forEach((a) => { labels[a.category] = a.category_label || a.category; });
    return labels;
  }, [artifacts]);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return artifacts.filter((a) => (category === 'all' || a.category === category) && (
      !q || [a.uri, a.step_name, a.pipeline_name, a.node_id].some((v) => v && v.toLowerCase().includes(q))
    ));
  }, [artifacts, category, query]);

  const download = async (artifact) => {
    try {
      const blob = await apiService.downloadArtifact(artifact.uri);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      // A folder comes as a zip: name it after the folder and its parent (processed-3.zip).
      link.download = blob.type === 'application/zip'
        ? `${displayName(artifact.uri).replace(/\//g, '-')}.zip`
        : baseName(artifact.uri);
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setNotice({ severity: 'error', text: `Download failed: ${await errorMessage(err)}` });
    }
  };

  const copy = async (uri) => {
    try {
      await navigator.clipboard.writeText(uri);
      setNotice({ severity: 'success', text: 'Path copied' });
    } catch {
      setNotice({ severity: 'warning', text: uri });
    }
  };

  const categories = Object.keys(counts).sort((a, b) => categoryLabel[a].localeCompare(categoryLabel[b]));

  return (
    <Box>
      <Box>
        <Stack
          direction="row"
          spacing={1}
          sx={{
            alignItems: "center",
            mb: 2
          }}>
          <Typography variant="h6" sx={{ flexGrow: 1 }}>Artifacts</Typography>
          {toolbarQuery === undefined && <TextField
            size="small"
            placeholder="Search path, step or pipeline"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            slotProps={{ input: { startAdornment: <InputAdornment position="start"><SearchIcon fontSize="small" /></InputAdornment> } }}
          />}
          <Tooltip title="Refresh">
            <IconButton onClick={load} aria-label="Refresh artifacts"><RefreshIcon /></IconButton>
          </Tooltip>
        </Stack>

        <Stack
          direction="row"
          spacing={1}
          useFlexGap
          sx={{
            flexWrap: "wrap",
            mb: 2
          }}>
          <Chip
            label={`All (${artifacts.length})`}
            color={category === 'all' ? 'primary' : 'default'}
            variant={category === 'all' ? 'filled' : 'outlined'}
            onClick={() => setCategory('all')}
          />
          {categories.map((c) => (
            <Chip
              key={c}
              label={`${categoryLabel[c]} (${counts[c]})`}
              color={category === c ? 'primary' : 'default'}
              variant={category === c ? 'filled' : 'outlined'}
              onClick={() => setCategory(c)}
            />
          ))}
        </Stack>

        {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ mb: 2 }}>{notice.text}</Alert>}
        {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}
        {loading && <CircularProgress size={24} />}
        {!loading && !error && shown.length === 0 && (
          <Typography
            sx={{
              color: "text.disabled",
              textAlign: "center",
              py: 4
            }}>
            {artifacts.length === 0
              ? 'No artifacts yet. Datasets, tokenizers and models appear here once a pipeline step finishes.'
              : 'No artifact matches the filter.'}
          </Typography>
        )}
        {shown.length > 0 && (
          <Box sx={{ overflowX: 'auto' }}>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell>Type</TableCell>
                  <TableCell>Name</TableCell>
                  <TableCell>Produced by</TableCell>
                  <TableCell>When</TableCell>
                  <TableCell align="right">Actions</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {shown.map((a) => {
                  const local = a.location === 'local';
                  return (
                    <TableRow key={`${a.execution_id}:${a.node_id}:${a.kind}:${a.uri}`} hover>
                      <TableCell>
                        <Chip size="small" label={a.category_label || a.category} color={CATEGORY_COLOR[a.category] || 'default'} />
                      </TableCell>
                      <TableCell sx={{ minWidth: 220, maxWidth: 420 }}>
                        <Typography
                          variant="body2"
                          sx={{
                            fontWeight: 500,
                            wordBreak: 'break-word'
                          }}>{names[a.uri] || displayName(a.uri)}</Typography>
                        <Typography
                          variant="caption"
                          sx={{
                            color: "text.secondary",
                            wordBreak: 'break-all'
                          }}>
                          {a.uri}{a.location === 's3' ? ' (object-store copy)' : ''}
                        </Typography>
                      </TableCell>
                      <TableCell>
                        <Typography variant="body2">{a.step_name || a.node_id}</Typography>
                        <Typography variant="caption" sx={{
                          color: "text.secondary"
                        }}>{a.pipeline_name || a.execution_id}</Typography>
                      </TableCell>
                      <TableCell sx={{ whiteSpace: 'nowrap' }}>{formatTime(a.started_at)}</TableCell>
                      <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>
                        {local && (
                          <Tooltip title="Download">
                            <IconButton size="small" aria-label="Download" onClick={() => download(a)}><DownloadIcon fontSize="small" /></IconButton>
                          </Tooltip>
                        )}
                        {a.location === 'url' && (
                          <Tooltip title="Open">
                            <IconButton size="small" aria-label="Open" component="a" href={a.uri} target="_blank" rel="noopener noreferrer">
                              <OpenIcon fontSize="small" />
                            </IconButton>
                          </Tooltip>
                        )}
                        <Tooltip title="Lineage">
                          <IconButton size="small" aria-label="Lineage" onClick={() => navigate(lineageHref(a.uri))}><LineageIcon fontSize="small" /></IconButton>
                        </Tooltip>
                        <Tooltip title="Copy path">
                          <IconButton size="small" aria-label="Copy path" onClick={() => copy(a.uri)}><CopyIcon fontSize="small" /></IconButton>
                        </Tooltip>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </Box>
        )}
      </Box>
    </Box>
  );
};

// Artifacts (d21): a column view (category, artifact, file and a preview) or the list view, with the view switch, the
// item count and the search in the toolbar.
export const ArtifactsTab = () => {
  const [params, setParams] = useSearchParams();
  // The list is the default view. A link that names an artifact (`artifact=`, from an evaluation or a model) opens the
  // column view, where that artifact is selected; `view=` in the address always wins.
  const view = params.get('view') || (params.get('artifact') ? 'columns' : 'list');
  const [query, setQuery] = useState('');
  const navigate = useNavigate();
  const [notice, setNotice] = useState(null);
  const summary = useApiData(getArtifactSummary);
  const s = summary.data;

  const setView = (next) => setParams((prev) => {
    const p = new URLSearchParams(prev);
    p.set('view', next);
    return p;
  });
  const download = async (artifact) => {
    try {
      const blob = await apiService.downloadArtifact(artifact.uri);
      saveBlob(blob, blob.type === 'application/zip' ? `${displayName(artifact.uri).replace(/\//g, '-')}.zip` : baseName(artifact.uri));
    } catch (err) {
      setNotice({ severity: 'error', text: `Download failed: ${await errorMessage(err)}` });
    }
  };
  const copy = async (uri) => {
    try {
      await navigator.clipboard.writeText(uri);
      setNotice({ severity: 'success', text: 'Path copied' });
    } catch {
      setNotice({ severity: 'warning', text: uri });
    }
  };

  const extra = (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
      <SegmentedControl
        variant="pill"
        ariaLabel="View as"
        sx={{ ml: '10px', gap: 0 }}
        value={view}
        onChange={setView}
        options={[
          { id: 'list', ariaLabel: 'List view', label: <DesignIcon name="listView" size={14} strokeWidth={2} /> },
          { id: 'columns', ariaLabel: 'Column view', label: <DesignIcon name="columnView" size={14} strokeWidth={2} /> },
        ]}
      />
      {s && (
        <Typography component="span" sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }} noWrap>
          {`${s.total} ${s.total === 1 ? 'item' : 'items'}${s.project_name ? ` in ${s.project_name}` : ''}`}
        </Typography>
      )}
    </Box>
  );

  return (
    <>
      <PageHeading title="Artifacts" beside={extra}>
        <ToolbarSearch value={query} onChange={setQuery} placeholder="Path, step or run" ariaLabel="Search artifacts" />
      </PageHeading>
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)} sx={{ mb: 2 }}>{notice.text}</Alert>}
      {view === 'list' ? <ArtifactListView query={query} /> : (
        <Box sx={{ m: '-18px -20px', height: { xs: 'auto', md: 'var(--page-height, calc(100dvh - 52px))' }, overflow: 'hidden' }}>
          {summary.error && <Alert severity="error" sx={{ m: 2 }}>{summary.error}</Alert>}
          <ArtifactColumns summary={s} query={query} onDownload={download} onLineage={(uri) => navigate(lineageHref(uri))} onCopy={copy} />
        </Box>
      )}
    </>
  );
};
