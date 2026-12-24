// Data sources (d21 "DataSources", /data-sources): browse public hubs and connected storage, search a hub with filters
// and fit notes, and import a result as a dataset or a new version of one.
import { useEffect, useMemo, useState } from 'react';
import { Alert, Box, Button, InputBase, LinearProgress } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { DesignIcon, FormDialog, fullBleedSx, useConfirm } from '../../components/ui';
import ActionNotice from '../../components/ui/ActionNotice';
import ListPane from '../../components/ui/ListPane';
import PageHeading from '../../components/ui/PageHeading';
import SegmentedControl from '../../components/ui/SegmentedControl';
import useApiData from '../../hooks/useApiData';
import usePlannedAction from '../../hooks/usePlannedAction';
import { createConnection, deleteConnection, getConnectionForm, getConnections, updateConnection, getFilters, getProviders, searchHub, listSecrets } from './api';
import ImportDialog from './ImportDialog';
import ResultCard from './ResultCard';
import SourcesPane from './SourcesPane';
import StorageBrowser from './StorageBrowser';
import Can from '../../components/ui/Can.jsx';

const TYPE_LABEL = { datasets: 'Datasets', models: 'Models' };
const field = { height: 26, border: 1, borderColor: 'line.frame', borderRadius: '5px', fontSize: 12, bgcolor: 'background.paper', boxSizing: 'border-box' };

export default function DataSources() {
  const navigate = useNavigate();
  const providers = useApiData(getProviders);
  const connections = useApiData(getConnections);
  const providerList = useMemo(() => providers.data || [], [providers.data]);
  const [picked, setPicked] = useState(null);
  const provider = providerList.find((p) => p.id === picked)
    || providerList.find((p) => p.kind === 'hub' && p.status === 'available') || null;
  const action = usePlannedAction();
  const [confirm, confirmDialog] = useConfirm();
  const [connecting, setConnecting] = useState(null); // 'new' or the connection being edited
  const [browsingId, setBrowsingId] = useState(null); // a storage connection opened for browsing, instead of a hub
  const browsed = browsingId ? (connections.data || []).find((c) => c.id === browsingId) || null : null;

  // null until the user types: the box then shows the query the results answer.
  const [text, setText] = useState(null);
  const [q, setQ] = useState('');
  useEffect(() => {
    const t = setTimeout(() => setQ((text ?? '').trim()), 400);
    return () => clearTimeout(t);
  }, [text]);
  const [typeChoice, setType] = useState(null);
  const type = typeChoice || provider?.result_types?.[0] || 'datasets';
  const [sortChoice, setSort] = useState(null);
  const sort = sortChoice || provider?.sort_options?.[0]?.value;

  const providerId = provider?.id;
  const filters = useApiData(() => providerId && getFilters(providerId, { q, type }), `${providerId}|${q}|${type}`);
  const [chosen, setChosen] = useState({ for: null, ids: [] });
  // No chip is applied until it is picked: the hub ANDs filters, so applying every suggested chip found nothing.
  const activeFilters = chosen.for === filters.data ? chosen.ids : [];
  const toggleFilter = (id) => setChosen({
    for: filters.data, ids: activeFilters.includes(id) ? activeFilters.filter((x) => x !== id) : [...activeFilters, id],
  });

  const filterKey = activeFilters.join(',');
  // A hub that needs credentials (Kaggle) is searched once a project secret holding them is picked.
  const secrets = useApiData(listSecrets);
  const [secretChoice, setSecretChoice] = useState('');
  const tokenSecret = provider?.needs_secret ? secretChoice : '';
  const waitingForSecret = Boolean(provider?.needs_secret && !tokenSecret);
  const results = useApiData(
    () => providerId && sort && !waitingForSecret && searchHub(providerId, { q, type, sort, filters: activeFilters, tokenSecret }),
    `${providerId}|${q}|${type}|${sort}|${filterKey}|${tokenSecret}|${waitingForSecret}`,
  );
  const [selectedRef, setSelectedRef] = useState(null);
  const [importing, setImporting] = useState(null);

  const removeConnection = async (c) => {
    const ok = await confirm({
      title: `Remove ${c.display_uri ?? c.uri}?`,
      message: 'The connection is forgotten. Nothing in the bucket or folder is deleted, and datasets already imported stay.',
      confirmLabel: 'Remove', destructive: true,
    });
    if (ok) action.run(() => deleteConnection(c.id).then(connections.reload), `Removed ${c.display_uri ?? c.uri}.`);
  };
  const editing = connecting && connecting !== 'new' ? connecting : null;
  const editInitial = useMemo(
    () => (editing ? { provider_id: editing.provider_id, uri: editing.uri, access: editing.access, secret_name: editing.secret_name || '' } : undefined),
    [editing],
  );

  const items = results.data?.items || [];
  const selected = selectedRef ?? items.find((i) => !i.imported)?.ref;

  return (
    <Box sx={{ ...fullBleedSx, flexDirection: 'column' }}>
      <PageHeading
        title={browsed ? 'Connected storage' : provider?.name || 'Data sources'}
        beside={provider && !browsed && (
          <Box sx={{ ...field, width: 318, minWidth: 0, flexShrink: 1, display: 'flex', alignItems: 'center', gap: '6px', px: '8px' }}>
            <DesignIcon name="search" size={13} strokeWidth={2} color="text.secondary" />
            <InputBase value={text ?? results.data?.query ?? ''} onChange={(e) => setText(e.target.value)} placeholder={`Search ${provider.name}`}
                       inputProps={{ 'aria-label': `Search ${provider.name}` }} sx={{ fontSize: 12, flexGrow: 1, '& input': { p: 0, height: 24 }, '& input::placeholder': { color: 'text.primary', opacity: 1 } }} />
          </Box>
        )}
      >
        {!browsed && provider?.result_types?.length > 1 && (
          <SegmentedControl variant="pill" ariaLabel="Result type" value={type} onChange={setType}
                            options={provider.result_types.map((t) => ({ id: t, label: TYPE_LABEL[t] || t }))} />
        )}
        {provider?.needs_secret && !browsed && (
          <Box component="select" aria-label="Credentials secret" value={secretChoice} onChange={(e) => setSecretChoice(e.target.value)}
               sx={{ ...field, font: 'inherit', borderRadius: '6px', fontSize: 12, color: 'text.primary' }}>
            <option value="">Credentials secret…</option>
            {(secrets.data || []).map((s) => <option key={s.name} value={s.name}>{s.name}</option>)}
          </Box>
        )}
        {provider && !browsed && (
          <Box component="select" aria-label="Sort" value={sort} onChange={(e) => setSort(e.target.value)}
               sx={{ ...field, font: 'inherit', borderRadius: '6px', fontSize: 12, color: 'text.primary' }}>
            {provider.sort_options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </Box>
        )}
      </PageHeading>
      <ListPane
        title="Sources"
        actions={(
          <Can action="write" what="add a connection"><Button variant="outlined" sx={{ height: 24, minHeight: 24, fontSize: 12, fontWeight: 400 }}
                  onClick={() => setConnecting('new')}>
            Add Connection…
          </Button></Can>
        )}
      >
        {providers.error && <Alert severity="error">{providers.error}</Alert>}
        <SourcesPane providers={providerList} connections={connections.data || []} selected={browsed ? null : provider?.id} browsing={browsed?.id}
                     onSelect={(id) => { setBrowsingId(null); setPicked(id); }} onBrowse={(c) => setBrowsingId(c.id)}
                     onEdit={setConnecting} onRemove={removeConnection} />
      </ListPane>
      <ActionNotice notice={action.notice} onClose={action.clear} />

      {browsed ? <StorageBrowser key={browsed.id} connection={browsed} /> : (
        <>
      <Box sx={{ p: '10px 20px', display: 'flex', gap: '8px', flexWrap: 'wrap', borderBottom: 1, borderColor: 'gridline' }}>
        {(filters.data || []).map((f) => {
          const on = activeFilters.includes(f.id);
          return (
            <Box key={f.id} component="button" type="button" title={f.suggested ? `${f.group} · suggested for the data in this project` : f.group} onClick={() => toggleFilter(f.id)}
                 sx={{ font: 'inherit', p: '3px 10px', borderRadius: '12px', fontSize: 12, lineHeight: 'normal', cursor: 'pointer', border: 1, borderColor: on ? 'primary.main' : 'line.control', bgcolor: on ? 'background.tint' : 'background.paper', color: on ? 'info.main' : 'text.primary', fontWeight: f.suggested ? 600 : 400 }}>
              {f.label}
            </Box>
          );
        })}
        <Box sx={{ flexGrow: 1 }} />
        {results.data?.total != null && (
          <Box component="span" sx={{ fontSize: 11, color: 'text.secondary', alignSelf: 'center' }}>{`${results.data.total.toLocaleString()} results`}</Box>
        )}
      </Box>
      {results.loading && <LinearProgress />}
      {results.error && <Alert severity="error">{results.error}</Alert>}
      {waitingForSecret && (
        <Box sx={{ p: '14px 20px', fontSize: 12, color: 'text.secondary' }}>
          {`${provider.name} needs credentials: pick a project secret holding ${provider.note?.replace('Needs a secret ', '') || 'them'} above. Add one under Secrets (allowed for data collection).`}
        </Box>
      )}
      {!results.loading && !waitingForSecret && !items.length && provider && <Box sx={{ p: '14px 20px', fontSize: 12, color: 'text.secondary' }}>No results.</Box>}
      {!provider && !providers.loading && <Box sx={{ p: '14px 20px', fontSize: 12, color: 'text.secondary' }}>No public source is available.</Box>}
      <Box sx={{ p: '14px 20px', display: 'grid', gap: '12px', gridTemplateColumns: 'repeat(auto-fill, minmax(270px, 1fr))', alignContent: 'start' }}>
        {items.map((item) => (
          <ResultCard
            key={item.ref}
            item={item}
            selected={item.ref === selected}
            onSelect={() => setSelectedRef(item.ref)}
            onImport={setImporting}
            onOpen={(imported) => navigate(`/datasets/${encodeURIComponent(imported.dataset_id)}`)}
          />
        ))}
      </Box>
      <Box sx={{ m: 'auto 20px 16px', p: '10px 12px', borderRadius: '8px', bgcolor: 'background.tint', color: 'info.main', fontSize: 12, lineHeight: 1.45 }}>
        {type === 'models'
          ? 'Model results are listed for reference; importing a model is done from the model import screen.'
          : 'Imports run in the sandbox and become a new dataset version in this project. Remote code in dataset scripts is off by default.'}
      </Box>
        </>
      )}
      {connecting && (
        <FormDialog
          title={editing ? 'Edit storage connection' : 'Add storage connection'} submitLabel={editing ? 'Save' : 'Add'}
          loadForm={getConnectionForm}
          initial={editInitial}
          onSubmit={(body) => (editing ? updateConnection(editing.id, { ...body, secret_name: body.secret_name || null }) : createConnection(body))}
          onClose={() => setConnecting(null)}
          onDone={() => { setConnecting(null); connections.reload(); }}
        />
      )}
      {confirmDialog}
      {importing && <ImportDialog providerId={provider.id} item={importing} onClose={() => setImporting(null)} />}
    </Box>
  );
}
