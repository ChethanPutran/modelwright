// Model registry (d21 "Models"): registered models, a model's versions with stage and headline metrics, and the
// selected version's evaluation, lineage and reproducibility record; promote, download, deploy, export. Register…
// and Add Version… take a model a run wrote (fields from the backend's forms); Delete… removes a version or the model
// from the registry. Without models the screen is the Models empty state.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Divider, Menu, MenuItem, Typography } from '@mui/material';
import { MONO_STACK } from '../../components/Theme';
import { useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { runLogsPath } from '../../navigation/objectRoutes';
import { FormDialog, Panel, ToolbarActions, smallButtonSx, useConfirm } from '../../components/ui';
import KeyValueList from '../../components/ui/KeyValueList';
import MasterList from '../../components/ui/MasterList';
import PageHeading from '../../components/ui/PageHeading';
import ProjectEmptyScreen from '../../components/ProjectEmptyScreen';
import ConfusionMatrix from '../../components/ui/ConfusionMatrix';
import { useApiData } from '../../hooks/useApiData';
import { usePagedList } from '../../hooks/usePagedList';
import { offsetPage } from '../../utils/offsetPage';
import { runAction, errorText } from '../../utils/plannedAction';
import { saveBlob } from '../../utils/download';
import { formatMetric, keyLabel, metricNote } from '../../utils/metricFormat';
import {
  addModelVersion, createModel, deleteModel, deleteModelVersion, deployModel, downloadArtifact, getModel, getModelCreateForm,
  getModelVersion, getVersionForm, listModels, updateModelVersion,
} from './api';
import VersionTable from './VersionTable';
import DiscussionButton from '../../components/collaboration/DiscussionButton';
import LineageStrip from '../../components/lineage/LineageStrip';
import ArtifactStatus from '../Runs/Lineage/ArtifactStatus';
import Can from '../../components/ui/Can.jsx';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { FileDownloadOutlined } from '@mui/icons-material';

const STAGE_ACTIONS = [
  { stage: 'production', label: 'Promote to production' },
  { stage: 'staging', label: 'Move to staging' },
  { stage: 'archived', label: 'Archive' },
];

const modelLine = (m) => {
  const versions = `${m.version_count} ${m.version_count === 1 ? 'version' : 'versions'}`;
  if (m.production_version) return `${versions} · v${m.production_version} in production`;
  if (m.staging_version) return `${versions} · staging`;
  return `${versions} · ${(m.task_label || keyLabel(m.task)).toLowerCase()}`;
};

// "sha256:9c41d27a…e07b" -> "sha256 9c41…e07b".
const shortHash = (hash) => {
  const [algo, value] = String(hash).includes(':') ? String(hash).split(':') : ['', String(hash)];
  const short = value.length > 12 ? `${value.slice(0, 4)}…${value.slice(-4)}` : value;
  return algo ? `${algo} ${short}` : short;
};

const Reproducibility = ({ record }) => (record ? (
  <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 12px', fontSize: 12, mt: '4px', lineHeight: 'normal' }}>
    {[
      ['Code version', record.code_version && `commit ${record.code_version}`],
      ['Environment', record.environment],
      ['Data hash', record.data_hash && shortHash(record.data_hash), true],
      ['Seed', record.seed],
    ].filter(([, v]) => v !== null && v !== undefined && v !== '').flatMap(([k, v, mono]) => [
      <Box key={`${k}-k`} component="span" sx={{ color: 'text.secondary' }}>{k}</Box>,
      <Box key={`${k}-v`} component="span" sx={mono ? { fontFamily: MONO_STACK, fontSize: 12 } : null}>{v}</Box>,
    ])}
  </Box>
) : null);

// The evaluation of a model that has no confusion matrix (a regression, a language model): its headline metrics.
const EvaluationFigures = ({ metrics, labels }) => (
  <KeyValueList look="grid" labelWidth={100} rows={Object.entries(metrics || {}).map(([k, v]) => [
    labels?.[k] || keyLabel(k), [formatMetric(v), metricNote(k, v)].filter(Boolean).join(' · '),
  ])} />
);

function ModelDetail({ name, onDeleted }) {
  const [confirm, confirmDialog] = useConfirm();
  const [addingVersion, setAddingVersion] = useState(false);
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [menu, setMenu] = useState(null);
  const [notice, setNotice] = useState(null);
  const modelLoader = useCallback(() => getModel(name), [name]);
  const model = useApiData(modelLoader);
  const versions = model.data?.versions || [];
  // Promote… acts on the newest version (the candidate), whichever one is selected.
  const newest = Math.max(0, ...versions.map((v) => v.version));
  const latestStage = versions.find((v) => v.version === newest)?.stage;
  const chosen = Number(params.get('version'));
  const selected = versions.find((v) => v.version === chosen)
    || versions.find((v) => v.stage === 'production') || versions[0] || null;
  const selectedVersion = selected?.version;
  const versionLoader = useCallback(
    () => (selectedVersion ? getModelVersion(name, selectedVersion) : Promise.resolve(null)),
    [name, selectedVersion],
  );
  const detail = useApiData(versionLoader);
  const version = detail.data?.summary ? { ...selected, ...detail.data.summary } : selected;
  const uri = version?.model_uri || version?.uri || null;

  const setStage = async (stage) => {
    setMenu(null);
    setNotice(await runAction(() => updateModelVersion(name, newest, { stage }), `v${newest} is now ${stage}.`));
    model.reload();
  };

  const download = async () => {
    try {
      const blob = await downloadArtifact(uri);
      saveBlob(blob, blob.type === 'application/zip' ? `${name}-v${version.version}.zip` : uri.split('/').pop());
    } catch (err) {
      setNotice({ severity: 'error', text: errorText(err) });
    }
  };

  const deploy = async () => {
    const ok = await confirm({
      title: `Deploy ${name} v${version.version}?`, message: 'It is served by a new Docker model server.', confirmLabel: 'Deploy',
    });
    if (!ok) return;
    try {
      const job = await deployModel(uri);
      setNotice({ severity: 'success', text: `Deployment started (job ${job.job_id}).` });
    } catch (err) {
      setNotice({ severity: 'error', text: errorText(err) });
    }
  };

  const removeVersion = async () => {
    setMenu(null);
    const ok = await confirm({
      title: `Delete ${name} v${version.version}?`,
      message: 'The version leaves the registry; the model files its run wrote are kept. A deployed version cannot be deleted.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    const outcome = await runAction(() => deleteModelVersion(name, version.version), `Deleted v${version.version}.`);
    setNotice(outcome);
    if (outcome.severity === 'success') {
      setParams((p) => { const next = new URLSearchParams(p); next.delete('version'); return next; });
      model.reload();
    }
  };

  const removeModel = async () => {
    setMenu(null);
    const ok = await confirm({
      title: `Delete ${name}?`,
      message: `${name} and its ${versions.length} ${versions.length === 1 ? 'version' : 'versions'} leave the registry; the model files are kept. A model with a deployed version cannot be deleted.`,
      confirmLabel: 'Delete Model', destructive: true,
    });
    if (!ok) return;
    const outcome = await runAction(() => deleteModel(name), `Deleted ${name}.`);
    if (outcome.severity === 'success') onDeleted();
    else setNotice(outcome);
  };

  if (model.error) return <Alert severity="error">{model.error}</Alert>;
  if (!model.data) return null;
  const m = model.data;
  const facts = [
    m.task_label || keyLabel(m.task),
    m.classes?.length ? `${m.classes.length} classes` : null,
    m.graph_name ? `graph ${m.graph_name}` : null,
  ].filter(Boolean).join(' · ');
  const versionPath = version ? `/models/${encodeURIComponent(name)}/versions/${version.version}` : '';

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, minWidth: 0, lineHeight: 'normal' }}>
      {confirmDialog}
      <ToolbarActions>
        {version && <DiscussionButton target={{ kind: 'model_version', id: `${name}:${version.version}` }} label={`${name} v${version.version}`} />}
        {version?.source?.execution_id && (
          <Button variant="outlined" title="The log of the run step that made this version" onClick={() => navigate(runLogsPath(version.source.execution_id, version.source.node_id))}>Logs</Button>
        )}
        <ActionButton icon={FileDownloadOutlined} label="Download" disabled={!uri} onClick={download}/>
        <Button variant="outlined" onClick={(e) => setMenu(e.currentTarget)}>
          {newest ? `Promote v${newest}…` : 'Promote…'}
        </Button>
        <Can action="deploy" what="deploy a model"><Button variant="contained" sx={{ px: '14px' }} disabled={!uri} onClick={deploy}>Deploy…</Button></Can>
      </ToolbarActions>
      {uri && <ArtifactStatus uri={uri} quiet />}
      {/* Promote…: the stage of the newest version, then the version's other pages (export, card, report). */}
      <Menu anchorEl={menu} open={Boolean(menu)} onClose={() => setMenu(null)}>
        {STAGE_ACTIONS.map((a) => (
          <Can key={a.stage} action="write" what="change a model's stage">
            <MenuItem disabled={!newest || latestStage === a.stage} onClick={() => setStage(a.stage)}>{a.label}</MenuItem>
          </Can>
        ))}
        <Divider />
        <MenuItem disabled={!version} onClick={() => navigate(`${versionPath}/export`)}>Export…</MenuItem>
        <MenuItem disabled={!version} onClick={() => navigate(`${versionPath}/card`)}>Model card</MenuItem>
        {detail.data?.evaluation_report_id && (
          <MenuItem onClick={() => navigate(`/evaluation/${detail.data.evaluation_report_id}`)}>Evaluation report</MenuItem>
        )}
        <Divider />
        <Can action="write" what="add a model version"><MenuItem onClick={() => { setMenu(null); setAddingVersion(true); }}>Add version…</MenuItem></Can>
        {version && <Can action="write" what="delete a model version"><MenuItem sx={{ color: 'error.main' }} onClick={removeVersion}>{`Delete v${version.version}…`}</MenuItem></Can>}
        <Can action="write" what="delete a model"><MenuItem sx={{ color: 'error.main' }} onClick={removeModel}>Delete model…</MenuItem></Can>
      </Menu>
      {addingVersion && (
        <FormDialog title={`Add a version to ${name}`} submitLabel="Add Version" loadForm={getVersionForm}
          onSubmit={(body) => addModelVersion(name, body)} onClose={() => setAddingVersion(false)}
          onDone={(created) => {
            setAddingVersion(false);
            setNotice({ severity: 'success', text: `Registered v${created.version}.` });
            model.reload();
          }} />
      )}

      <PageHeading title={m.name} subtitle={facts} />
      {m.description && <Typography variant="body2" sx={{
        color: "text.secondary"
      }}>{m.description}</Typography>}
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <LineageStrip uri={uri} label={version && `${m.name} v${version.version}`} />
      <VersionTable
        versions={versions}
        metricLabels={m.metric_labels}
        selected={version?.version}
        onSelect={(v) => setParams((p) => { const next = new URLSearchParams(p); next.set('version', v); return next; })}
      />

      {version && (
        <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1fr) minmax(0, 1fr)' } }}>
          <Panel variant="card" title={`v${version.version} · ${detail.data?.confusion_matrix ? 'confusion matrix' : 'evaluation'}${detail.data?.evaluation_split
            ? ` (${detail.data.evaluation_split}${detail.data.evaluation_samples
              ? `, ${detail.data.evaluation_samples.toLocaleString()} ${detail.data.evaluation_unit || 'samples'}` : ''})` : ''}`}>
            {detail.data?.confusion_matrix
              ? <ConfusionMatrix labels={detail.data.confusion_matrix.labels} matrix={detail.data.confusion_matrix.matrix}
                                 shortLabels={detail.data.confusion_matrix.short_labels} columnLabels={detail.data.confusion_matrix.column_labels}
                                 showToggle={false} scale="bands" headAlign="left" cellRadius="3px" labelWidth={90} />
              : detail.data?.evaluation_report_id
                ? <EvaluationFigures metrics={detail.data.summary?.metrics} labels={m.metric_labels} />
                : <Typography variant="body2" sx={{
              color: "text.secondary"
            }}>No evaluation of this version yet.</Typography>}
          </Panel>
          <Panel variant="card" title={`v${version.version} · reproducibility`}>
            <Reproducibility record={detail.data?.reproducibility} />
          </Panel>
        </Box>
      )}
    </Box>
  );
}

// Models are listed 30 at a time; more are read when the end of the list is reached.
const loadModelsPage = offsetPage(30, listModels);
const idOfModel = (m) => m.name;

export default function Models() {
  const navigate = useNavigate();
  const { modelName } = useParams();
  const list = usePagedList(loadModelsPage, 'models|page', idOfModel);
  const models = list.data || [];
  const selected = modelName || models[0]?.name || null;
  const [registering, setRegistering] = useState(false);
  const register = registering && (
    <FormDialog title="Register a model" submitLabel="Register" loadForm={getModelCreateForm} onSubmit={createModel}
      onClose={() => setRegistering(false)}
      onDone={(created) => { setRegistering(false); list.reload(); navigate(`/models/${encodeURIComponent(created.name)}`); }} />
  );
  const registerButton = (
    <Can action="write" what="register a model"><Button size="small" variant="outlined" sx={smallButtonSx} onClick={() => setRegistering(true)}>Register…</Button></Can>
  );

  if (list.data && models.length === 0 && !modelName) {
    return (
      <>
        <ProjectEmptyScreen area="models" title="Models" toolbar={registerButton} />
        {register}
      </>
    );
  }

  return (
    <Box sx={{ minWidth: 0 }}>
      {register}
      <MasterList
        title="Models"
        actions={registerButton}
        loading={list.loading}
        items={models.map((m) => ({ id: m.name, primary: m.name, secondary: modelLine(m) }))}
        selectedId={selected}
        onSelect={(id) => navigate(`/models/${encodeURIComponent(id)}`)}
        empty="No registered models yet."
        more={list.more}
      />
      {list.error && <Alert severity="error">{list.error}</Alert>}
      {selected && (
        <ModelDetail key={selected} name={selected} onDeleted={() => { list.reload(); navigate('/models'); }} />
      )}
    </Box>
  );
}
