// Automations (redesign screen "Automations"): rules that run pipelines on a trigger. A source list of the project's
// automations, and the selected one as WHEN → IF → THEN cards with its run history. Types and their fields come from
// GET /automations/catalog.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, LinearProgress, TextField, Typography } from '@mui/material';
import PageHeading from '../../components/ui/PageHeading';
import { useConfirm } from '../../components/ui';
import { errorText, runAction } from '../../utils/plannedAction';
import { shortDeploymentId } from '../../utils/metricFormat';
import { deploymentTitle } from '../Deployments/format';
import { withToggle } from './draft.js';
import * as api from './api';
import AutomationList from './AutomationList.jsx';
import StepCards from './StepCards.jsx';
import RunHistory from './RunHistory.jsx';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, DriveFileRenameOutline } from '@mui/icons-material';

const newDraft = (catalog) => ({
  id: null,
  name: 'New automation',
  enabled: true,
  revision: null,
  trigger: { type: catalog.triggers.find((t) => !t.disabled)?.id || catalog.triggers[0]?.id || '', config: {} },
  conditions: [],
  actions: [],
});

export default function Automations() {
  const [catalog, setCatalog] = useState(null);
  const [list, setList] = useState({ items: [], loaded: false });
  const [selectedId, setSelectedId] = useState(null);
  const [draft, setDraft] = useState(null);
  const [runs, setRuns] = useState({ items: [], error: null });
  const [pickers, setPickers] = useState({ datasets: [], pipelines: [], deployments: [] });
  const [templates, setTemplates] = useState([]);
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);
  const [version, setVersion] = useState(0);

  const fail = (err) => setNotice({ severity: 'error', text: errorText(err) });

  useEffect(() => {
    let cancelled = false;
    api.getCatalog().then((c) => { if (!cancelled) setCatalog(c); }).catch((e) => !cancelled && fail(e));
    api.getTemplates().then((t) => { if (!cancelled) setTemplates(Array.isArray(t) ? t : []); }).catch(() => {}); // templates are a convenience
    Promise.allSettled([api.listDatasets(), api.listPipelines(), api.listDeployments()]).then(([ds, pl, dep]) => {
      if (cancelled) return;
      setPickers({
        datasets: ds.status === 'fulfilled' && Array.isArray(ds.value) ? ds.value.map((d) => ({ value: d.id, label: d.name })) : [],
        pipelines: pl.status === 'fulfilled' && Array.isArray(pl.value) ? pl.value.map((p) => ({ value: p.id, label: p.name })) : [],
        deployments: dep.status === 'fulfilled' ? (dep.value || []).map((d) => ({ value: d.deployment_id, label: `${deploymentTitle(d)} · ${shortDeploymentId(d.deployment_id)}` })) : [],
      });
    });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    api.listAutomations()
      .then((items) => {
        if (cancelled) return;
        setList({ items: Array.isArray(items) ? items : [], loaded: true });
        setSelectedId((id) => id ?? items?.[0]?.id ?? null);
      })
      .catch((e) => { if (!cancelled) { setList({ items: [], loaded: true }); fail(e); } });
    return () => { cancelled = true; };
  }, [version]);

  useEffect(() => {
    if (!selectedId) return undefined;
    let cancelled = false;
    api.getAutomation(selectedId)
      .then((a) => { if (!cancelled) setDraft(a); })
      .catch((e) => !cancelled && fail(e));
    return () => { cancelled = true; };
  }, [selectedId]);

  // Read again after every action, so Run Now shows its run.
  useEffect(() => {
    if (!selectedId) return undefined;
    let cancelled = false;
    api.listRuns(selectedId)
      .then((page) => { if (!cancelled) setRuns({ items: page?.items || [], error: null }); })
      .catch((e) => { if (!cancelled) setRuns({ items: [], error: errorText(e) }); });
    return () => { cancelled = true; };
  }, [selectedId, version]);

  const select = (id) => { setNotice(null); setSelectedId(id); };

  const act = async (call, onData, doneText) => {
    setBusy(true);
    const outcome = await runAction(call, doneText);
    setBusy(false);
    if (outcome.data) { onData?.(outcome.data); setVersion((v) => v + 1); }
    setNotice(outcome.text ? outcome : null);
  };

  const save = () => act(
    () => (draft.id ? api.saveAutomation(draft.id, api.toWrite(draft, draft.revision)) : api.createAutomation(api.toWrite(draft))),
    (saved) => { setDraft(saved); setSelectedId(saved.id); },
    'Saved.',
  );
  // A copy starts paused, so a scheduled one does not run before it is edited.
  const duplicate = () => act(() => api.createAutomation(api.toWrite({ ...draft, name: `${draft.name} (copy)`, enabled: false })), (saved) => setSelectedId(saved.id));
  const toggle = (a, enabled) => act(() => api.toggleAutomation(a.id, enabled), (saved) => setDraft((d) => withToggle(d, saved)));
  const runNow = () => act(() => api.runNow(draft.id), null, 'Run started.');
  const [confirm, confirmDialog] = useConfirm();
  const rename = async () => {
    const name = await confirm({ title: `Rename ${draft.name}`, input: { label: 'Name', value: draft.name }, confirmLabel: 'Rename' });
    if (!name || name === draft.name) return;
    act(() => api.saveAutomation(draft.id, api.toWrite({ ...draft, name }, draft.revision)), setDraft, `Renamed to ${name}.`);
  };
  const remove = async () => {
    const ok = await confirm({
      title: `Delete ${draft.name}?`,
      message: 'The automation and its run history are deleted. Runs it started are kept.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    setBusy(true);
    const outcome = await runAction(() => api.deleteAutomation(draft.id), `Deleted ${draft.name}.`);
    setBusy(false);
    setNotice(outcome);
    if (outcome.severity === 'success') {
      setDraft(null);
      setSelectedId(null);
      setVersion((v) => v + 1);
    }
  };
  // A template opens as an unsaved draft; what the user still has to pick is listed above it.
  const createFromTemplate = (t) => {
    setSelectedId(null);
    setRuns({ items: [], error: null });
    setDraft({ id: null, name: t.name, enabled: true, revision: null, trigger: t.trigger, conditions: t.conditions, actions: t.actions });
    setNotice({ severity: 'info', text: `${t.description} Still to pick: ${t.needs.join('; ')}.` });
  };
  const createNew = () => { setNotice(null); setSelectedId(null); setRuns({ items: [], error: null }); setDraft(newDraft(catalog)); };

  const optionsFor = (field) => {
    if (field.options) return null;
    if (field.key === 'dataset_id') return pickers.datasets;
    if (field.key === 'pipeline_id') return pickers.pipelines;
    if (field.key === 'deployment_id') return pickers.deployments;
    return null;
  };

  const actionNotes = draft && catalog
    ? draft.actions.map((a) => catalog.actions.find((s) => s.id === a.type)?.description).filter(Boolean)
    : [];

  return (
    <Box sx={{ minWidth: 0 }}>
      <PageHeading
        title={draft?.name || 'Automations'}
        subtitle={draft ? [draft.created_by && `Created by ${draft.created_by.name}`, draft.run_as && `runs as the ${draft.run_as}`].filter(Boolean).join(' · ') : ''}
      >
        <Can action="write" what="run an automation"><Button variant="outlined" onClick={runNow} disabled={busy || !draft?.id}>Run Now</Button></Can>
        <Can action="write" what="duplicate an automation"><Button variant="outlined" onClick={duplicate} disabled={busy || !draft?.id}>Duplicate</Button></Can>
        <Can action="write" what="rename an automation"><ActionButton icon={DriveFileRenameOutline} label="Rename…" onClick={rename} disabled={busy || !draft?.id}/></Can>
        <Can action="write" what="delete an automation"><ActionButton icon={DeleteOutlineOutlined} label="Delete…" color="error" onClick={remove} disabled={busy || !draft?.id}/></Can>
        <Can action="write" what="save an automation"><Button variant="contained" onClick={save} disabled={busy || !draft || !draft.name?.trim()}>Save</Button></Can>
      </PageHeading>

      <AutomationList automations={list.items} selectedId={selectedId} onSelect={select} onToggle={toggle} onNew={catalog ? createNew : undefined} templates={templates} onTemplate={createFromTemplate} />

      <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5, minWidth: 0, mt: '-2px', lineHeight: 'normal', '& .MuiTypography-root': { lineHeight: 'normal' } }}>
        {(!catalog || !list.loaded) && <LinearProgress />}
        {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}
        {draft && catalog && (
          <>
            {!draft.id && (
              <TextField
                size="small"
                label="Name"
                value={draft.name}
                onChange={(e) => setDraft({ ...draft, name: e.target.value })}
                sx={{ maxWidth: 480 }}
              />
            )}
            <StepCards automation={draft} catalog={catalog} optionsFor={optionsFor} onChange={setDraft} />
            {actionNotes.map((text) => (
              <Box key={text} sx={{ p: '9px 12px', borderRadius: '8px', bgcolor: 'background.tint', color: 'info.main', fontSize: 12 }}>{text}</Box>
            ))}
            {draft.id && <RunHistory runs={runs.items} error={runs.error} />}
          </>
        )}
        {!draft && list.loaded && list.items.length === 0 && (
          <Typography variant="body2" sx={{
            color: "text.secondary"
          }}>Create an automation to run a pipeline on a schedule or when data changes.</Typography>
        )}
      </Box>
      {confirmDialog}
    </Box>
  );
}
