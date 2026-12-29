// Deployments (d21 "Deployments"): the project's model servers with status and target; one deployment's endpoint,
// health, 24 h traffic, latency and replicas, a test request, a code snippet; restart, remove, monitor, roll out.
// Without deployments the screen is the Deployments empty state; its Deploy a Model opens Models, where Deploy… is.
import { useCallback, useState } from 'react';
import { Alert, Box, Button, Typography } from '@mui/material';
import { useNavigate, useParams } from 'react-router-dom';
import { runLogsPath } from '../../navigation/objectRoutes';
import { SegmentedControl, StatTile, ToolbarActions, designTileSx, useConfirm } from '../../components/ui';
import MasterList from '../../components/ui/MasterList';
import PageHeading from '../../components/ui/PageHeading';
import ProjectEmptyScreen from '../../components/ProjectEmptyScreen';
import { statusLabel } from '../../components/ui/status';
import { MONO_STACK } from '../../components/Theme';
import { useApiData } from '../../hooks/useApiData';
import { usePagedList } from '../../hooks/usePagedList';
import { offsetPage } from '../../utils/offsetPage';
import { runAction, errorText } from '../../utils/plannedAction';
import { formatPercent, sinceText } from '../../utils/metricFormat';
import {
  getDeployment, getStageCatalog, listDeployments, removeDeployment, restartDeployment, startDeployment, stopDeployment,
  upgradeDeployment,
} from './api';
import { deploymentLine, deploymentTitle, replicaLine } from './format';
import { stopStart } from './keys';
import TryIt from './TryIt';
import LiveLogs from './LiveLogs';
import Keys from './Keys';
import Access from './Access';
import { codeSx } from './codeSx';
import Can from '../../components/ui/Can.jsx';
import LineageStrip from '../../components/lineage/LineageStrip';
import ArtifactStatus from '../Runs/Lineage/ArtifactStatus';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, SystemUpdateAltOutlined } from '@mui/icons-material';

// "Coming soon" targets come from the deployment stage's catalog options (disabled = planned), never from here.
const comingSoon = (catalog) => {
  const stages = catalog?.stages || catalog || [];
  const stage = Array.isArray(stages) ? stages.find((s) => s.id === 'deployment') : null;
  const field = [...(stage?.fields || []), ...(stage?.advancedFields || [])].find((f) => f.key === 'deployment_target');
  return (field?.options || []).filter((o) => o.disabled).map((o) => o.label);
};

const Usage = ({ usage }) => {
  const langs = Object.keys(usage || {});
  const [lang, setLang] = useState(langs[0]);
  if (!langs.length) return null;
  const current = usage[lang] !== undefined ? lang : langs[0];
  return (
    <>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <Typography component="span" sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', lineHeight: 'normal' }}>Call it from code</Typography>
        {langs.length > 1 && (
          <SegmentedControl variant="pill" ariaLabel="Language" value={current} onChange={setLang}
                            options={langs.map((l) => ({ id: l, label: l }))} />
        )}
      </Box>
      <Box component="pre" sx={codeSx}>{usage[current]}</Box>
    </>
  );
};

// "12 ms ago", "40 s ago", "3 min ago".
const ageText = (health) => {
  const ms = health.age_ms;
  if (typeof ms === 'number' && ms < 1000) return `${ms} ms ago`;
  if (typeof ms === 'number' && ms < 60000) return `${Math.round(ms / 1000)} s ago`;
  return `${sinceText(health.checked_at)} ago`;
};
const HEALTH_LABEL = { ok: 'OK', failing: 'Failing', unknown: 'Unknown' };
const HEALTH_COLOR = { ok: 'success.main', failing: 'error.main', unknown: 'text.secondary' };
const windowLabel = (w) => String(w || '').replace(/^(\d+)([a-z]+)$/, '$1 $2');

const tileSx = { ...designTileSx, flex: '1 1 120px' };
const Tile = ({ label, value, hint, color, onClick }) => (
  <StatTile
    sx={{ ...tileSx, ...(onClick && { cursor: 'pointer', '&:hover': { borderColor: 'line.control' } }) }}
    label={label}
    value={value}
    valueSx={{ fontSize: 18, color }}
    hint={hint}
    onClick={onClick}
  />
);

function DeploymentDetail({ deploymentId, onChanged }) {
  const navigate = useNavigate();
  const [notice, setNotice] = useState(null);
  const [logsOpen, setLogsOpen] = useState(false);
  const [keysOpen, setKeysOpen] = useState(false);
  const [accessOpen, setAccessOpen] = useState(false);
  const loader = useCallback(() => getDeployment(deploymentId), [deploymentId]);
  const { data, error, reload } = useApiData(loader);

  const [confirm, confirmDialog] = useConfirm();
  const restart = async () => {
    const ok = await confirm({
      title: 'Restart this deployment?',
      message: 'All its replicas are restarted. Requests in flight fail and the endpoint is unavailable until they are healthy again.',
      confirmLabel: 'Restart', destructive: true,
    });
    if (!ok) return;
    setNotice(await runAction(() => restartDeployment(deploymentId), 'Restarting all replicas.'));
  };
  const stopOrStart = async (action) => {
    if (action === 'stop') {
      const ok = await confirm({
        title: 'Stop this deployment?',
        message: 'Its containers are stopped but kept, with the image and the API keys; Start brings it back. Clients get no answers while it is stopped.',
        confirmLabel: 'Stop', destructive: true,
      });
      if (!ok) return;
      setNotice(await runAction(() => stopDeployment(deploymentId), 'Stopped. Start brings it back.'));
    } else {
      setNotice({ severity: 'info', text: 'Starting: waiting for the model server to become healthy…' });
      setNotice(await runAction(() => startDeployment(deploymentId), 'Started.'));
    }
    onChanged();
    reload();
  };
  const remove = async () => {
    const cloud = data && data.summary.target !== 'docker';
    const failed = data?.summary?.status === 'failed';
    const answer = await confirm({
      title: failed ? 'Dismiss this failed deployment?' : 'Remove this deployment?',
      message: failed
        ? 'It is removed from the list; the run that tried to start it stays in Pipeline Runs.'
        : cloud
          ? 'Its cloud endpoint is deleted. Clients calling it stop getting answers.'
          : 'Its containers are stopped and deleted and an active rollout ends. Clients calling the endpoint stop getting answers.',
      confirmLabel: failed ? 'Dismiss' : 'Remove', destructive: true,
      checkbox: data?.summary?.target === 'docker' ? { label: 'Also delete its model images' } : undefined,
    });
    if (!answer) return;
    try {
      const result = await removeDeployment(deploymentId, Boolean(answer.checked));
      const what = result.endpoint_name ? `the endpoint ${result.endpoint_name}` : `${result.removed_containers?.length ?? 0} containers`;
      setNotice({ severity: 'success', text: `Removed ${what}.` });
      onChanged();
      navigate('/deployments');
    } catch (err) {
      setNotice({ severity: 'error', text: errorText(err) });
    }
  };
  const upgrade = async () => {
    const ok = await confirm({
      title: 'Upgrade for rollouts?',
      message: 'The model server image is rebuilt with the current server and a new routing token, and the replicas are '
        + 'recreated one at a time on the same ports. Deployments made before rollouts need this once; on a newer one '
        + 'it rotates the routing token.',
      confirmLabel: 'Upgrade',
    });
    if (!ok) return;
    setNotice({ severity: 'info', text: 'Upgrading: rebuilding the image and recreating the replicas…' });
    setNotice(await runAction(() => upgradeDeployment(deploymentId), 'Upgraded: the deployment can now be rolled out.'));
    onChanged();
  };

  const base = `/deployments/${encodeURIComponent(deploymentId)}`;
  const monitoring = () => navigate(`${base}/monitoring`);
  const rolloutLabel = data?.summary?.active_rollout_id
    ? 'Rollout'
    : `Roll out${data?.candidate_version ? ` v${data.candidate_version}` : ''}…`;
  const toolbar = (
    <>
      <ToolbarActions>
        <Button variant="outlined" title="The startup log while it deploys, then the model servers' output as it is written" onClick={() => setLogsOpen(true)}>Live logs</Button>
        {data?.summary?.execution_id && (
          <Button variant="outlined" title="The log of the run step that deployed it" onClick={() => navigate(runLogsPath(data.summary.execution_id, data.summary.node_id))}>Run log</Button>
        )}
        <Button variant="outlined" onClick={() => navigate(`${base}/rollouts`)}>{rolloutLabel}</Button>
        {data?.summary?.target === 'docker' && <Can action="deploy" what="upgrade a deployment"><ActionButton icon={SystemUpdateAltOutlined} label="Upgrade…" onClick={upgrade}/></Can>}
        {data?.policy && <Button variant="outlined" title="Rate and concurrency limits, CORS and stored requests, changed without deploying again" onClick={() => setAccessOpen(true)}>Access</Button>}
        {data?.api_key_required && <Button variant="outlined" onClick={() => setKeysOpen(true)}>API keys</Button>}
        {data && stopStart(data.summary) && (
          <Can action="deploy" what="stop or start a deployment">
            <Button variant="outlined" onClick={() => stopOrStart(stopStart(data.summary))}>{stopStart(data.summary) === 'stop' ? 'Stop' : 'Start'}</Button>
          </Can>
        )}
        <Can action="deploy" what="restart a deployment"><Button variant="outlined" onClick={restart}>Restart</Button></Can>
        <Can action="deploy" what="remove a deployment"><ActionButton icon={DeleteOutlineOutlined} label="Remove…" color="error" onClick={remove}/></Can>
      </ToolbarActions>
      {confirmDialog}
      <LiveLogs deploymentId={deploymentId} open={logsOpen} onClose={() => setLogsOpen(false)} />
      <Keys deploymentId={deploymentId} open={keysOpen} onClose={() => setKeysOpen(false)} />
      <Access deploymentId={deploymentId} policy={data?.policy} open={accessOpen} onClose={() => setAccessOpen(false)} onSaved={reload} />
    </>
  );
  if (error) return <>{toolbar}<Alert severity="error">{error}</Alert></>;
  if (!data) return toolbar;
  const s = data.summary;
  const t = data.traffic_24h;
  const route = (data.routes[0] || '').split(' ').pop();
  const url = s.endpoint ? `${s.endpoint}${route}` : null;
  const h = data.health;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2, minWidth: 0, lineHeight: 'normal' }}>
      {toolbar}
      <PageHeading wrap="narrow" title={deploymentTitle(s)} subtitle={deploymentLine(s, data.target_label)} />
      {s.status === 'failed' && s.error && <Alert severity="error">{`This deployment failed: ${s.error}`}</Alert>}
      {s.model_uri && <ArtifactStatus uri={s.model_uri} quiet />}
      <LineageStrip deploymentId={deploymentId} />
      {notice && <Alert severity={notice.severity} onClose={() => setNotice(null)}>{notice.text}</Alert>}

      <Box sx={{ display: 'flex', alignItems: 'center', gap: '10px', p: '10px 12px', border: 1, borderColor: 'divider', borderRadius: '8px', fontSize: 12, flexWrap: 'wrap' }}>
        <Box component="span" sx={{ color: 'text.secondary' }}>Endpoint</Box>
        <Box component="span" sx={{ fontFamily: MONO_STACK, fontSize: 12, lineHeight: 1.55 }}>{url || 'not running'}</Box>
        {url && (
          <Button variant="outlined" sx={{ minHeight: 24, height: 24, px: '10px', borderRadius: '5px', fontSize: 12, minWidth: 0 }}
                  onClick={() => navigator.clipboard?.writeText(url)}>
            Copy
          </Button>
        )}
        <Box sx={{ flexGrow: 1 }} />
        <Box component="span" sx={{ color: 'text.secondary' }}>
          {data.api_key_required ? 'API key required · create per-user keys under API keys' : 'No API key required'}
        </Box>
      </Box>

      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px' }}>
        <Tile label="Health" value={`● ${HEALTH_LABEL[h.status] || statusLabel(h.status)}`} color={HEALTH_COLOR[h.status]}
              hint={`${h.path} ${ageText(h)}`} onClick={monitoring} />
        {t ? (
          <>
            <Tile label={`Requests, ${windowLabel(t.window)}`} value={t.requests.toLocaleString('en-US')} hint={`${formatPercent(t.error_rate)} errors`} onClick={monitoring} />
            <Tile label="Latency p50 / p95" value={`${t.latency_p50_ms ?? '—'} / ${t.latency_p95_ms ?? '—'} ms`} hint={data.runtime_label} onClick={monitoring} />
          </>
        ) : (
          <Tile label="Requests" value="—" hint="not recorded by the model server yet" />
        )}
        <Tile label="Replicas" value={`${s.replicas_ready} / ${s.replicas_desired}`} hint="containers ready" />
      </Box>

      <Box sx={{ display: 'grid', gap: '14px', gridTemplateColumns: { xs: '1fr', lg: 'repeat(2, minmax(0, 1fr))' } }}>
        <TryIt deploymentId={deploymentId} routes={data.routes} inputKind={data.input_kind} lastTry={data.last_try}>
          <Usage usage={data.usage} />
        </TryIt>
      </Box>
    </Box>
  );
}

// Deployments are listed 30 at a time; more are read when the end of the list is reached.
const loadDeploymentsPage = offsetPage(30, listDeployments);
const idOfDeployment = (d) => d.deployment_id;

export default function Deployments() {
  const navigate = useNavigate();
  const { deploymentId } = useParams();
  const list = usePagedList(loadDeploymentsPage, 'deployments|page', idOfDeployment);
  const catalog = useApiData(getStageCatalog);
  const deployments = list.data || [];
  const selected = deploymentId || deployments[0]?.deployment_id || null;
  const soon = comingSoon(catalog.data);

  if (list.data && deployments.length === 0 && !deploymentId) {
    return <ProjectEmptyScreen area="deployments" title="Deployments" onAction={{ deployments: () => navigate('/models') }} />;
  }

  return (
    <Box sx={{ minWidth: 0 }}>
      <MasterList
        title="Deployments"
        loading={list.loading}
        items={deployments.map((d) => ({
          id: d.deployment_id,
          primary: deploymentTitle(d),
          secondary: d.status === 'failed' && d.error
            ? `● ${statusLabel(d.status)} · ${d.error}`
            : `● ${statusLabel(d.status)} · ${replicaLine(d)}`,
        }))}
        selectedId={selected}
        onSelect={(id) => navigate(`/deployments/${encodeURIComponent(id)}`)}
        empty="No deployments yet. Deploy a model version from Models."
        more={list.more}
        note={soon.length ? `Coming soon: ${soon.join(', ')}.` : null}
      />
      {list.error && <Alert severity="error">{list.error}</Alert>}
      {selected && <DeploymentDetail key={selected} deploymentId={selected} onChanged={list.reload} />}
    </Box>
  );
}
