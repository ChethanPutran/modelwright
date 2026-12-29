// The labeling workspace of one task: the current item, class buttons with their keys, the queue (ordered by model
// uncertainty), the model's suggestion and the labelers' agreement. Keys: a class key picks it, Enter submits, S skips,
// Cmd/Ctrl+Z removes the annotation just submitted.
import { useEffect, useState } from 'react';
import { Alert, Box, Button, ButtonBase, LinearProgress, Tooltip } from '@mui/material';
import { flowingBleedSx } from '../../components/ui';
import ActionNotice from '../../components/ui/ActionNotice';
import MeterRow from '../../components/ui/MeterRow';
import PageHeading from '../../components/ui/PageHeading';
import useApiData from '../../hooks/useApiData';
import usePlannedAction from '../../hooks/usePlannedAction';
import ApiImage from '../../components/ui/ApiImage';
import {
  deleteAnnotation, exportAnnotations, getItem, getQueue, getTask, saveVersion, skipItem, submitAnnotation,
} from './api';
import DisagreementsDialog from './DisagreementsDialog';
import ImageStage from './ImageStage';
import SaveVersionDialog from './SaveVersionDialog';
import SidePanel from './SidePanel';
import Can from '../../components/ui/Can.jsx';

const QUEUE_ORDER = { uncertainty: 'queue ordered by model uncertainty', random: 'queue in random order', sequential: 'queue in dataset order' };
const QUEUE_STATE = { labelled: 'Labelled', current: 'Current item', pending: 'Next', skipped: 'Skipped' };

export default function Workspace({ taskId }) {
  const task = useApiData(() => getTask(taskId), `task|${taskId}`);
  const queue = useApiData(() => getQueue(taskId), `queue|${taskId}`);
  const queueItems = queue.data?.items || [];
  const [picked, setPicked] = useState(null);
  const itemId = picked || queueItems.find((q) => q.state === 'current')?.item_id || queueItems[0]?.item_id;
  const item = useApiData(() => itemId && getItem(taskId, itemId), `item|${taskId}|${itemId}`);
  const [choice, setChoice] = useState({ item: null, label: null });
  const label = choice.item === itemId ? choice.label : item.data?.suggestion?.label || null;
  const [lastAnnotation, setLastAnnotation] = useState(null);
  const [dialog, setDialog] = useState(null);
  const action = usePlannedAction();

  const t = task.data;

  const submit = async () => {
    if (!itemId || !label) return;
    const created = await action.run(() => submitAnnotation(taskId, itemId, { label, boxes: [] }), `Labelled ${item.data?.file_name} as ${label}.`);
    if (created) { setLastAnnotation(created); queue.reload(); task.reload(); setPicked(null); }
  };
  const skip = async () => {
    if (!itemId) return;
    const done = await action.run(() => skipItem(taskId, itemId), 'Skipped; it moves to the end of your queue.');
    if (done) { queue.reload(); setPicked(null); }
  };
  const undo = async () => {
    if (!lastAnnotation) return;
    const done = await action.run(() => deleteAnnotation(taskId, lastAnnotation.id), 'Removed your last label.');
    if (done) { setLastAnnotation(null); setPicked(lastAnnotation.item_id); queue.reload(); task.reload(); }
  };

  useEffect(() => {
    const onKey = (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) || dialog) return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const cls = t?.classes.find((c) => c.key === e.key);
      if (cls) setChoice({ item: itemId, label: cls.name });
      else if (e.key === 'Enter') submit();
      else if (e.key.toLowerCase() === 's') skip();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  if (task.error) return <Alert severity="error">{task.error}</Alert>;
  if (!t) return <LinearProgress />;

  return (
    <Box sx={{ ...flowingBleedSx, flexDirection: 'column' }}>
      <PageHeading
        title={`Label: ${t.name}`}
        subtitle={`Task: ${t.task_label} · ${t.labelers.length} labeler${t.labelers.length === 1 ? '' : 's'} · ${QUEUE_ORDER[t.queue_order] || t.queue_order}`}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: 12, whiteSpace: 'nowrap', flexShrink: 0 }}>
          <Box sx={{ width: 140, height: 6, borderRadius: '3px', bgcolor: 'divider' }}>
            <Box sx={{ width: `${Math.round((100 * t.labelled) / (t.total || 1))}%`, height: 6, borderRadius: '3px', bgcolor: 'primary.main' }} />
          </Box>
          {`${t.labelled.toLocaleString()} / ${t.total.toLocaleString()} labelled`}
        </Box>
        <Can action="write" what="label items"><Button variant="outlined" disabled={action.busy || !itemId} onClick={skip}>Skip</Button></Can>
        <Can action="write" what="label items"><Button variant="contained" disabled={action.busy || !label} onClick={submit} sx={{ px: '14px', whiteSpace: 'nowrap', flexShrink: 0 }}>Submit ↵</Button></Can>
      </PageHeading>
      <ActionNotice notice={action.notice} onClose={action.clear} />
      {item.error && <Alert severity="warning">{item.error}</Alert>}
      <ImageStage item={item.data} tools={t.tools} toolKeys={t.tool_keys} />
      <Box sx={{ p: '12px 16px', borderTop: 1, borderColor: 'divider', display: 'flex', flexDirection: 'column', gap: '10px' }}>
        <Box sx={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          {t.classes.map((c) => {
            const on = c.name === label;
            return (
              <ButtonBase
                key={c.name}
                onClick={() => setChoice({ item: itemId, label: c.name })}
                aria-pressed={on}
                sx={{
                  flex: '1 1 120px', boxSizing: 'content-box', justifyContent: 'flex-start', gap: '8px', p: '8px 10px', borderRadius: '8px', fontFamily: 'inherit', fontSize: 13, lineHeight: 'normal',
                  border: on ? 2 : 1, borderColor: on ? 'primary.main' : 'divider', bgcolor: on ? 'background.tint' : 'background.paper',
                }}
              >
                <Box component="span" sx={{ width: 20, height: 20, boxSizing: 'content-box', borderRadius: '5px', border: 1, borderColor: 'line.control', bgcolor: 'background.paper', color: 'text.primary', fontSize: 12, fontWeight: 600, display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}>
                  {c.key}
                </Box>
                <Box component="span" sx={{ fontWeight: on ? 600 : 400 }}>{c.name}</Box>
              </ButtonBase>
            );
          })}
        </Box>
        <Box sx={{ display: 'flex', gap: '6px', alignItems: 'center', overflowX: 'auto', p: '2px', m: '-2px' }}>
          <Box component="span" sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', mr: '6px' }}>Queue</Box>
          {queueItems.map((q) => (
            <Tooltip key={q.item_id} title={`#${q.position.toLocaleString()} · ${QUEUE_STATE[q.state]}${q.model_confidence != null ? ` · model confidence ${q.model_confidence.toFixed(2)}` : ''}`}>
              <ButtonBase
                onClick={() => setPicked(q.item_id)}
                sx={{
                  width: 52, height: 40, flexShrink: 0, borderRadius: '5px', bgcolor: 'action.hover', overflow: 'hidden',
                  outline: q.item_id === itemId ? 2 : 0, outlineStyle: 'solid', outlineColor: 'primary.main', outlineOffset: 1,
                }}
              >
                {q.thumbnail_url
                  ? <ApiImage src={q.thumbnail_url} sx={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                  : <Box component="span" sx={{ fontSize: 12, color: 'text.secondary' }}>{q.position.toLocaleString()}</Box>}
              </ButtonBase>
            </Tooltip>
          ))}
        </Box>
      </Box>
      <SidePanel
        task={t}
        item={item.data}
        busy={action.busy}
        onExport={(format) => action.run(() => exportAnnotations(taskId, format), 'Export downloaded.')}
        onSave={() => setDialog('save')}
        onDisagreements={() => setDialog('disagreements')}
      />
      {dialog === 'save' && (
        <SaveVersionDialog
          task={t}
          onClose={() => setDialog(null)}
          onSave={async (body) => {
            setDialog(null);
            await action.run(() => saveVersion(taskId, body), (res) => `Saving the labels as a new dataset version (job ${res.job_id}).`);
          }}
        />
      )}
      {dialog === 'disagreements' && (
        <DisagreementsDialog taskId={taskId} onClose={() => setDialog(null)} onOpen={(id) => { setPicked(id); setDialog(null); }} />
      )}
    </Box>
  );
}
