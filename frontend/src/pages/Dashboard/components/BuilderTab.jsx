// The pipeline canvas (Workspace design): stage palette | canvas with the run dock under it | inspector, edge to edge
// under the toolbar. It shows the builder's local pipeline, or a saved pipeline with its latest run (?pipeline=<id>,
// GET /pipelines/definitions/{id}). Stage forms, options and defaults come from the stage catalog.
import { useState, useCallback, useMemo, useEffect, useRef } from 'react';
import {
  Box, Typography, Dialog, DialogTitle, DialogContent, DialogActions, DialogContentText, Button, Alert, List, ListItem, ListItemText,
} from '@mui/material';
import { Warning as WarningIcon } from '@mui/icons-material';

import PipelineVisualizer from './PipelineVisualizer';
import { StageBuilderPanel } from './StageBuilderPanel';
import StagePalette from './builder/StagePalette';
import StageInspector from './builder/StageInspector';
import BuilderDock from './builder/BuilderDock';
import BuilderToolbar from './builder/BuilderToolbar';
import AssistantChat from './builder/AssistantChat';
import { usePageAssistant } from '../../../components/assistant/pageAssistant.js';
import { errorText } from '../../../utils/plannedAction';
import { pendingUserMessage, withoutMessage, withProposal, withReply, withStreamedText } from '../../ModelStudio/assistantMessages.js';
import SavedPipelinesDialog from './builder/SavedPipelinesDialog';
import RepeatDialog from './builder/RepeatDialog';
import { markRepeated, withoutStep } from './builder/repeats';
import { NODE_H, NODE_W, conditionChoices, draftCanvas, elapsed, nodesFromDefinition, nodesFromStages, placeNodes } from './builder/canvasModel';
import { centredPosition } from '../../../utils/alignGuides';
import * as builderApi from './builder/api';
import { rehydrateJobs } from '../../../utils/rehydrateJobs';
import { pipelineJsonOf, validationBody, validationProblems } from '../../../utils/pipelineValidation';
import { planConnection } from './builder/connect';
import { runSaved } from './builder/savedCanvas';
import { onBuilderPrefill, peekBuilderPrefill, clearBuilderPrefill } from '../../../utils/builderPrefill';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { CodeBlock, DesignIcon, PaletteSheet, fullBleedSx, smallButtonSx, useConfirm } from '../../../components/ui';
import { alpha } from '@mui/material/styles';
import { apiService } from '../../../services/api';
import useApiData from '../../../hooks/useApiData';
import useClock from '../../../hooks/useClock';
import { STAGE_DEFINITIONS } from '../../../constants/pipelineStages';
import { formatAgo } from '../../../utils/format';

import {
  findBrokenArtifactRefs,
  findInvalidStages,
  describeMissing,
} from '../../../utils/pipelineDependencies';
import { findCycle, getPipelineEdges, getStageLevels } from '../../../utils/pipelineEdges';
import { getAvailableArtifacts, parseArtifact } from '../../../utils/artifacts';
import { DATA_INPUT_KEYS } from '../../../utils/dataInput';
import { useInputColumns, useUploadedDatasets } from './builder/useInputData';
import {
  canRunStage as canRunStageUtil,
  getUpstreamStageIds,
} from '../../../utils/stageRunHelpers';
import Can from '../../../components/ui/Can.jsx';
import ActionButton from '../../../components/ui/ActionButton.jsx';
import { DeleteOutlineOutlined, FileDownloadOutlined, ScienceOutlined } from '@mui/icons-material';
import { createRecipeFromPipeline } from '../../Recipes/api';

const NEXT_STAGE_GAP = 60; // between a stage and a new one that reads it

/* ------------------------------------------------------------------ */
/* Cascade helpers                                                    */
/* ------------------------------------------------------------------ */

/**
 * Set of stage ids that are downstream of `startStageId`
 * (transitively), including `startStageId` itself.
 */
const getDownstreamClosure = (startStageId, pipeline) => {
  const closure = new Set([startStageId]);
  let changed = true;
  while (changed) {
    changed = false;
    pipeline.forEach((s) => {
      if (closure.has(s.id)) return;
      const upstream = getUpstreamStageIds(s.id, pipeline);
      if (upstream.some((u) => closure.has(u))) {
        closure.add(s.id);
        changed = true;
      }
    });
  }
  return closure;
};

// The canvas as the assistant is told of it.
const assistantCanvas = (name, steps, edges = []) => ({ name, nodes: steps.map(({ id, type, name: label, config }) => ({ id, type, name: label, config })), edges });

const defOf = (type) => STAGE_DEFINITIONS.find((d) => d.id === type) || null;

/* ------------------------------------------------------------------ */
/* Component                                                          */
/* ------------------------------------------------------------------ */

export const BuilderTab = ({
  pipeline,
  setPipeline,
  onRun,
  onSave,
  isRunning,
  notify,
  runStage,             // ← from Dashboard: execution.runStage
  executionId,
  executionLogs = [],
  definitionId = null,  // /pipelines/:id or ?pipeline=<id>: a saved pipeline
  pathRoute = false,    // the saved pipeline is in the path: opening another one navigates to its path
  onRunSaved,           // run the open saved pipeline as the server stores it
  onOpenRuns,
}) => {
  const [selectedId, setSelectedId] = useState(null);
  // The running stage that was deselected by a click on the background: it is not followed again until another runs.
  const [dismissedRunId, setDismissedRunId] = useState(null);
  const [pendingRemoval, setPendingRemoval] = useState(null);
  const [view, setView] = useState('canvas');
  const [dockTab, setDockTab] = useState('log');
  // Another page (Model Studio "Train") may have left a stage to start from: its form opens in the inspector.
  const [prefill] = useState(peekBuilderPrefill);
  const [adding, setAdding] = useState(() => (prefill && defOf(prefill.type) ? { type: prefill.type, config: prefill.config || null } : null));
  useEffect(() => {
    if (prefill) clearBuilderPrefill();
  }, [prefill]);
  // The guided project leaves one while the builder is open.
  useEffect(() => onBuilderPrefill(() => {
    const next = peekBuilderPrefill();
    if (!next || !defOf(next.type)) return;
    setAdding({ type: next.type, config: next.config || null });
    clearBuilderPrefill();
  }), []);

  /* ---------------- Saved pipeline (?pipeline=) ---------------- */

  const [definition, setDefinition] = useState(null);
  const [definitionDirty, setDefinitionDirty] = useState(false);
  const [code, setCode] = useState(null);
  useEffect(() => {
    if (!definitionId) return undefined;
    let alive = true;
    builderApi.getDefinition(definitionId)
      .then((d) => {
        if (!alive) return;
        setDefinition(d);
        setDefinitionDirty(false);
      })
      .catch((err) => alive && notify(`Could not open the pipeline: ${err.message}`, 'error'));
    return () => {
      alive = false;
    };
  }, [definitionId, notify]);
  const saved = Boolean(definitionId && definition);

  useEffect(() => {
    if (view !== 'code' || !saved) return undefined;
    let alive = true;
    builderApi.getDefinitionCode(definition.id).then((c) => alive && setCode(c?.text || '')).catch((err) => alive && setCode(`# ${err.message}`));
    return () => {
      alive = false;
    };
  }, [view, saved, definition?.id]);

  /* ---------------- Assistant (?assistant=<conversation id>, or "new") ---------------- */

  const [searchParams, setSearchParams] = useSearchParams();
  const [browsing, setBrowsing] = useState(false);
  const navigate = useNavigate();
  const setPipelineParam = (id) => (pathRoute ? navigate(id ? `/pipelines/${encodeURIComponent(id)}` : '/pipelines') : setSearchParams((p) => {
    const next = new URLSearchParams(p);
    if (id) next.set('pipeline', id); else next.delete('pipeline');
    return next;
  }));
  const savedPipelines = browsing && (
    <SavedPipelinesDialog
      currentId={definitionId}
      onClose={() => setBrowsing(false)}
      onOpen={(id) => { setBrowsing(false); setPipelineParam(id); }}
      onDeleted={(id) => { if (id === definitionId) { setDefinition(null); setPipelineParam(null); } }}
      onRenamed={(id) => {
        if (id === definitionId) builderApi.getDefinition(id).then(setDefinition).catch((err) => notify(err.message, 'error'));
      }}
    />
  );
  const conversationId = searchParams.get('assistant');
  const [conversation, setConversation] = useState(null);
  const [messages, setMessages] = useState([]);
  const [assistantBusy, setAssistantBusy] = useState(false);
  useEffect(() => {
    if (!conversationId) return undefined;
    let alive = true;
    const load = conversationId === 'new'
      ? builderApi.startConversation({ kind: 'pipeline', pipeline: { name: 'Pipeline Canvas', nodes: [], edges: [] }, graph_id: null, dataset_ids: null })
      : builderApi.getConversation(conversationId);
    load.then((c) => {
      if (!alive) return;
      setConversation(c);
      setMessages(c.messages || []);
    }).catch((err) => alive && notify(`Could not open the assistant: ${errorText(err)}`, 'error'));
    return () => {
      alive = false;
    };
  }, [conversationId, notify]);
  const assistant = Boolean(conversationId);
  const openAssistant = useCallback((open) => setSearchParams((prev) => {
    const next = new URLSearchParams(prev);
    if (open) next.set('assistant', 'new');
    else next.delete('assistant');
    return next;
  }), [setSearchParams]);
  // The floating assistant button opens this pane; a saved pipeline has none, so the floating chat is told its steps.
  const startAssistant = useCallback(() => openAssistant(true), [openAssistant]);
  const canvas = useMemo(() => (saved
    ? assistantCanvas(definition.name, definition.document.nodes.map((n) => ({ ...n, config: n.settings || {} })), definition.document.edges)
    : assistantCanvas('Pipeline Canvas', pipeline)), [saved, definition, pipeline]);
  usePageAssistant({ shown: assistant, open: saved ? null : startAssistant, pipeline: canvas });

  // The latest drafted pipeline that is still open.
  const draft = useMemo(() => [...messages].reverse().flatMap((m) => m.proposals || [])
    .find((p) => p.kind === 'draft_pipeline' && (p.status === 'pending' || p.status === 'partially_applied')) || null, [messages]);
  const drafts = useMemo(() => (assistant ? draftCanvas(draft) : { nodes: [], edges: [] }), [assistant, draft]);

  const updateProposal = useCallback((next) => setMessages((ms) => withProposal(ms, next)), []);
  // Record a decision on a proposal.
  const decide = useCallback(async (proposal, patch) => {
    try {
      const saved = await builderApi.patchProposal(conversation.id, proposal.id, patch);
      updateProposal(saved);
    } catch (err) {
      notify(`Could not update the proposal: ${errorText(err)}`, 'error');
    }
  }, [conversation, updateProposal, notify]);

  const acceptStep = useCallback((proposal, step) => {
    const ids = [...new Set([...(proposal.applied_step_ids || []), step.id])];
    decide(proposal, { status: ids.length === proposal.steps.length ? 'applied' : 'partially_applied', applied_step_ids: ids });
  }, [decide]);

  // Apply a draft: its steps that are builder stages join the pipeline (their jobs registered), in order.
  const applyDraft = useCallback(async () => {
    if (!draft) return;
    const known = draft.steps.filter((st) => defOf(st.type));
    const stages = known.map((st) => {
      const def = defOf(st.type);
      return { id: st.id, type: st.type, name: st.name, description: `${def.name} stage`, config: st.config || {}, color: def.color, summary: st.summary, status: 'pending', progress: 0 };
    });
    const rehydrated = await rehydrateJobs(stages);
    setPipeline((prev) => [...prev, ...rehydrated]);
    await decide(draft, { status: 'applied', applied_step_ids: draft.steps.map((st) => st.id) });
    const skipped = draft.steps.length - known.length;
    notify(`Applied ${known.length} step${known.length === 1 ? '' : 's'}${skipped ? `; ${skipped} without a builder stage left out` : ''}`, 'success');
  }, [draft, setPipeline, decide, notify]);

  // A fix updates steps of the open draft (matched by id).
  const applyFix = useCallback(async (fix) => {
    if (draft) {
      const byId = Object.fromEntries(fix.steps.map((st) => [st.id, st]));
      // The draft's problems are checked again with the next message; the fix answered them.
      updateProposal({ ...draft, steps: draft.steps.map((st) => (byId[st.id] ? { ...st, ...byId[st.id], action: st.action } : st)), problems: [] });
    }
    await decide(fix, { status: 'applied', applied_step_ids: fix.steps.map((st) => st.id) });
  }, [draft, updateProposal, decide]);

  const sendToAssistant = useCallback(async (text) => {
    if (!conversation) return;
    const pending = pendingUserMessage(text);
    setMessages((ms) => [...ms, pending]);
    setAssistantBusy(true);
    try {
      const context = {
        kind: 'pipeline',
        pipeline: assistantCanvas(conversation.title, pipeline),
        graph_id: null,
        dataset_ids: null,
      };
      let streamed = '';
      const reply = await builderApi.streamMessage(conversation.id, { text, context, focus_step: null }, (event, data) => {
        if (event !== 'text') return;
        streamed += data.text;
        setMessages((ms) => withStreamedText(ms, streamed));
      });
      setMessages((ms) => withReply(ms, pending.id, reply));
    } catch (err) {
      setMessages((ms) => withoutMessage(ms, pending.id)); // nothing was stored
      notify(`The assistant could not answer: ${errorText(err)}`, 'error');
    } finally {
      setAssistantBusy(false);
    }
  }, [conversation, pipeline, notify]);

  const runActive = saved ? definition.latest_run?.status === 'running' : isRunning || pipeline.some((s) => s.status === 'running');
  const now = useClock(runActive); // for the run's elapsed time

  /* ---------------- Cascade queue state ---------------- */

  const [runQueue, setRunQueue] = useState([]);   // stage ids in order
  const dispatchedRef = useRef(new Set());        // survives StrictMode double-effect

  const cascadeActive = runQueue.length > 0;

  /* ---------------- Derived analysis ---------------- */

  const brokenRefs = useMemo(() => findBrokenArtifactRefs(pipeline), [pipeline]);
  const invalidStages = useMemo(() => findInvalidStages(pipeline), [pipeline]);
  const cycle = useMemo(() => findCycle(pipeline), [pipeline]);

  // The server's check of what a run would be refused for (POST /pipelines/validate, ISS-0538), kept with the document
  // it checked: an edit makes it stale, and a stale check is not shown.
  const [serverCheck, setServerCheck] = useState(null);
  const validationKey = useMemo(
    () => JSON.stringify(saved ? definition.document : pipelineJsonOf(pipeline)),
    [saved, definition, pipeline],
  );
  const serverProblems = useMemo(
    () => (serverCheck?.key === validationKey ? serverCheck.problems : []),
    [serverCheck, validationKey],
  );
  const validateOnServer = useCallback(async () => {
    const response = await apiService.validatePipeline(validationBody({ definition: saved ? definition : null, pipeline }));
    const found = validationProblems(response);
    setServerCheck({ key: validationKey, problems: found });
    return found;
  }, [saved, definition, pipeline, validationKey]);

  const localProblems = useMemo(() => {
    if (saved) return [];
    const out = [];
    if (cycle) out.push({ severity: 'error', message: `Circular dependency: ${cycle.map((id) => pipeline.find((s) => s.id === id)?.name ?? id).join(' → ')}. Break the loop before running.` });
    brokenRefs.forEach(({ stage, fieldLabel }) => out.push({ severity: 'error', message: `${stage.name} → ${fieldLabel} points at an output that no longer exists` }));
    invalidStages.forEach(({ stage, missing }) => out.push({ severity: 'warning', message: `${stage.name} needs ${describeMissing(missing)}` }));
    pipeline.filter((s) => !s.jobId && defOf(s.type)?.startApi).forEach((s) => out.push({ severity: 'error', message: `${s.name} has no backend job: remove and add it again` }));
    return out;
  }, [saved, cycle, brokenRefs, invalidStages, pipeline]);
  const problems = useMemo(() => [...localProblems, ...serverProblems], [localProblems, serverProblems]);

  /* ---------------- Canvas model ---------------- */

  const edges = useMemo(() => (saved
    ? definition.document.edges
    : getPipelineEdges(pipeline).map((e) => ({ source: e.source, target: e.target, inputs: e.data.fields.map((f) => f.fieldLabel) }))),
  [saved, definition, pipeline]);

  const nodes = useMemo(() => {
    const cycleIds = new Set(cycle || []);
    const brokenIds = new Set(brokenRefs.map(({ stage }) => stage.id));
    const invalidIds = new Set(serverProblems.map((p) => p.stepId).filter(Boolean));
    const raw = saved ? nodesFromDefinition(definition) : nodesFromStages(pipeline);
    return placeNodes(markRepeated(raw, saved ? definition.document.repeats : null).map((n) => ({
      ...n,
      typeName: defOf(n.type)?.name,
      // The connection dots: a step takes input from others only through an artifact field, and hands on what it produces.
      hasInput: defOf(n.type) ? [...(defOf(n.type).fields || []), ...(defOf(n.type).advancedFields || [])].some((f) => f.type === 'artifact') : true,
      hasOutput: defOf(n.type) ? (defOf(n.type).produces || []).length > 0 : true,
      problem: cycleIds.has(n.id) ? 'cycle' : invalidIds.has(n.id) ? 'invalid' : brokenIds.has(n.id) ? 'broken' : null,
    })), edges);
  }, [saved, definition, pipeline, edges, cycle, brokenRefs, serverProblems]);

  // Which step supplies each input of each step, resolved by the backend as a run resolves it (a step may read from
  // steps that no arrow joins to it: the canvas draws those as dashed arrows and the inspector lists every input).
  const wiringDoc = useMemo(() => ({
    nodes: nodes.map((n) => ({ id: n.id, type: n.type, name: n.name, settings: n.settings || {}, position: { x: 0, y: 0 } })),
    edges: edges.map((e) => ({ source: e.source, target: e.target })),
  }), [nodes, edges]);
  const wiring = useApiData(() => (wiringDoc.nodes.length ? apiService.explainPipelineInputs(wiringDoc) : null),
    wiringDoc.nodes.length ? `wiring|${JSON.stringify(wiringDoc)}` : null);
  const impliedEdges = useMemo(() => Object.entries(wiring.data || {}).flatMap(([target, items]) => items
    .filter((i) => i.source_id && !i.direct)
    .map((i) => ({ source: i.source_id, target, implied: true, inputs: [i.label] }))), [wiring.data]);

  const [repeating, setRepeating] = useState(false);
  // What a repeat's conditions can read: the results of every step on the canvas.
  const repeatConditions = useMemo(() => nodes.flatMap((n) => {
    const outputs = STAGE_DEFINITIONS.find((d) => d.id === n.type)?.conditionOutputs || [];
    return outputs.map((o) => ({ value: `${n.id}.${o.path}`, label: `${n.name}: ${o.label}` }));
  }), [nodes]);
  const setRepeats = useCallback((repeats) => {
    setDefinition((d) => ({ ...d, document: { ...d.document, repeats } }));
    setDefinitionDirty(true);
  }, []);

  const runningId = nodes.find((n) => n.run?.status === 'running')?.id || null;
  const effectiveSelected = nodes.some((n) => n.id === selectedId) ? selectedId : runningId !== dismissedRunId ? runningId : null;
  const selected = nodes.find((n) => n.id === effectiveSelected) || null;
  const nameOf = (id) => nodes.find((n) => n.id === id)?.name || id;
  // What the selected step's "Run only if" can read: the condition outputs of the steps before it.
  const gateChoices = useMemo(
    () => (selected ? conditionChoices(selected.id, nodes, edges, STAGE_DEFINITIONS) : []),
    [selected, nodes, edges],
  );
  // What the selected step needs: the backend's account of every input (who supplies it, or that nothing does), else
  // the arrows into it and any typed-in path while that loads.
  const literalInputs = (selectedDef) => (!selected || !selectedDef ? [] : [...(selectedDef.fields || []), ...(selectedDef.advancedFields || [])]
    .filter((f) => f.type === 'artifact' && selected.settings?.[f.key] && !String(selected.settings[f.key]).startsWith('@stage:'))
    .map((f) => ({ input: f.label || f.key, literal: String(selected.settings[f.key]) })));
  const needsOf = selected ? wiring.data?.[selected.id] : null;
  const wired = !selected ? [] : needsOf
    ? needsOf.map((i) => ({
      input: i.label, kind: i.kind, status: i.status, required: i.required, fromId: i.source_id, fromName: i.source_name, literal: i.literal, through: i.source_id && !i.direct,
      // The setting behind the input, which the inspector lets the user change (empty: the arrow decides).
      field: i.field, value: selected.settings?.[i.field] || '', explicit: Boolean(selected.settings?.[i.field]),
    }))
    : [
      ...edges.filter((e) => e.target === selected.id)
        .map((e) => ({ input: e.input || e.inputs?.join(', ') || 'Output of the step before', fromId: e.source, fromName: nameOf(e.source) })),
      ...literalInputs(defOf(selected.type)),
    ];

  /* ---------------- Run state for the toolbar and dock ---------------- */

  const run = useMemo(() => {
    if (saved) {
      const r = definition.latest_run;
      return r ? { ...r, elapsed: r.status === 'running' ? elapsed(r.started_at, now) : '' } : null;
    }
    if (!runActive && !cascadeActive) return null;
    const done = pipeline.filter((s) => s.status === 'completed').length;
    return { execution_id: executionId, status: 'running', step: Math.min(done + 1, pipeline.length), steps: pipeline.length, elapsed: '' };
  }, [saved, definition, now, runActive, cascadeActive, pipeline, executionId]);

  const logLines = saved
    ? definition.latest_run?.log_tail || []
    : executionLogs.map((l) => `${new Date(l.timestamp).toLocaleTimeString([], { hour12: false })}  ${l.message}`);
  const liveLabel = runningId && run?.status === 'running' ? `${nameOf(runningId)} · live` : null;

  /* --------------------------- Add --------------------------- */

  // The steps of a saved pipeline in the shape the add form reads (it checks what the new step can take from them).
  const savedStages = useMemo(() => (saved
    ? definition.document.nodes.map((n) => ({ id: n.id, type: n.type, name: n.name || n.id, config: n.settings || {} }))
    : []), [saved, definition]);

  // A card the user dragged keeps its place: its position goes into the step (and, the first time, the places of the
  // others, which the automatic layout would otherwise shift).
  const moveStep = useCallback((id, position, all) => {
    const place = (step, key) => (key === id ? position : step.position || all?.[key] || null);
    if (!saved) {
      setPipeline((prev) => prev.map((s) => ({ ...s, position: place(s, s.id) })));
      return;
    }
    setDefinition((d) => ({ ...d, document: { ...d.document, nodes: d.document.nodes.map((n) => ({ ...n, position: place(n, n.id) })) } }));
    setDefinitionDirty(true);
  }, [saved, setPipeline]);

  // A new step goes to the middle of what the canvas shows (stepped aside from a card already there).
  const centerRef = useRef(null);
  const handleAdd = useCallback((incoming) => {
    // A stage that reads another one goes to its right, so the arrow between them shows.
    const source = nodes.find((n) => Object.values(incoming.config || {}).some((v) => parseArtifact(v)?.stageId === n.id));
    const centre = source
      ? { x: source.position.x + 1.5 * NODE_W + NEXT_STAGE_GAP, y: source.position.y + NODE_H / 2 }
      : centerRef.current?.();
    const node = centre && !incoming.position ? { ...incoming, position: centredPosition(centre, nodes, { w: NODE_W, h: NODE_H }) } : incoming;
    if (!saved) {
      setPipeline((prev) => [...prev, node]);
      return;
    }
    // A saved pipeline gets the step in its document (no job is registered); the arrows its settings imply are added too.
    setDefinition((d) => {
      const stages = [...d.document.nodes.map((n) => ({ id: n.id, type: n.type, name: n.name, config: n.settings || {} })), node];
      const known = new Set(d.document.edges.map((e) => `${e.source}>${e.target}`));
      const added = getPipelineEdges(stages)
        .filter((e) => e.target === node.id && !known.has(`${e.source}>${e.target}`))
        .map((e) => ({ source: e.source, target: e.target, input: e.data?.fields?.length === 1 ? e.data.fields[0].fieldKey : null }));
      return {
        ...d,
        document: {
          ...d.document,
          nodes: [...d.document.nodes, { id: node.id, type: node.type, name: node.name, summary: null, settings: node.config || {}, position: node.position || null }],
          edges: [...d.document.edges, ...added],
        },
      };
    });
    setDefinitionDirty(true);
    setSelectedId(node.id);
  }, [saved, setPipeline, nodes]);

  const pickStage = useCallback((type) => setAdding({ type, config: null }), []);

  /* --------------------------- Remove ------------------------ */

  const performRemove = useCallback(
    (id) => {
      if (saved) {
        setDefinition((d) => ({
          ...d,
          document: {
            ...d.document,
            nodes: d.document.nodes.filter((n) => n.id !== id),
            edges: d.document.edges.filter((e) => e.source !== id && e.target !== id),
            repeats: withoutStep(d.document.repeats, id),
          },
        }));
        setDefinitionDirty(true);
        setSelectedId((prev) => (prev === id ? null : prev));
        notify('Step removed. Save the pipeline to keep it.', 'info');
        return;
      }
      setPipeline((prev) => prev.filter((n) => n.id !== id));
      setSelectedId((prev) => (prev === id ? null : prev));
      notify('Stage removed from pipeline', 'info');
    },
    [saved, setPipeline, notify]
  );

  const handleRemove = useCallback(
    (id) => {
      const next = pipeline.filter((n) => n.id !== id);
      const nextInvalid = findInvalidStages(next);
      const nextBroken = findBrokenArtifactRefs(next);

      if (nextInvalid.length === 0 && nextBroken.length === 0) {
        performRemove(id);
        return;
      }

      const removedStage = pipeline.find((n) => n.id === id);
      setPendingRemoval({
        id,
        stageName: removedStage?.name ?? 'this stage',
        invalidStages: nextInvalid,
        brokenRefs: nextBroken,
      });
    },
    [pipeline, performRemove]
  );

  const confirmRemove = useCallback(() => {
    if (!pendingRemoval) return;
    performRemove(pendingRemoval.id);
    setPendingRemoval(null);
  }, [pendingRemoval, performRemove]);

  const cancelRemove = useCallback(() => setPendingRemoval(null), []);

  /* ------------------------ Clear / Export / Import --------- */

  const [confirm, confirmDialog] = useConfirm();
  const handleClearAll = useCallback(async () => {
    if (!pipeline.length) return;
    if (!(await confirm({
      title: 'Clear the pipeline?', message: 'Every stage is removed from the canvas. This cannot be undone.',
      confirmLabel: 'Clear', destructive: true,
    }))) return;
    setPipeline([]);
    setSelectedId(null);
    setRunQueue([]);
    notify('Pipeline cleared', 'info');
  }, [pipeline, setPipeline, notify, confirm]);

  const exportText = useMemo(() => JSON.stringify({
    pipeline,
    metadata: { version: '1.0', stageCount: pipeline.length, jobIds: pipeline.map((s) => s.jobId).filter(Boolean) },
  }, null, 2), [pipeline]);

  const handleExport = useCallback(() => {
    const uri = `data:application/json;charset=utf-8,${encodeURIComponent(exportText)}`;
    const a = document.createElement('a');
    a.setAttribute('href', uri);
    a.setAttribute('download', `pipeline_${Date.now()}.json`);
    a.click();
    notify('Pipeline exported successfully', 'success');
  }, [exportText, notify]);

  const handleImport = useCallback(() => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json';
    input.onchange = async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async (ev) => {
        try {
          const parsed = JSON.parse(ev.target.result);
          const importedPipeline = parsed.pipeline || parsed;
          if (!Array.isArray(importedPipeline)) throw new Error('Invalid pipeline format');
          // Structural checks first: don't waste API calls on a pipeline we're going to reject anyway.
          if (findCycle(importedPipeline)) {
            notify('Cannot import: pipeline has a circular dependency.', 'error');
            return;
          }
          const problemsFound = findInvalidStages(importedPipeline).length + findBrokenArtifactRefs(importedPipeline).length;
          notify(`Registering ${importedPipeline.length} job${importedPipeline.length > 1 ? 's' : ''} with the backend…`, 'info');
          // Imported jobIds refer to a previous backend session: re-register them.
          const rehydrated = await rehydrateJobs(importedPipeline);
          setPipeline(rehydrated);
          setRunQueue([]);
          const failedJobs = rehydrated.filter((s) => !s.jobId || s.status === 'failed');
          if (failedJobs.length > 0) notify(`Imported ${rehydrated.length} stages — failed to register: ${failedJobs.map((s) => s.name).join(', ')}`, 'warning');
          else if (problemsFound > 0) notify(`Imported ${rehydrated.length} stages — ${problemsFound} issue${problemsFound > 1 ? 's' : ''} found`, 'warning');
          else notify(`Imported ${rehydrated.length} stage${rehydrated.length > 1 ? 's' : ''} — ready to run`, 'success');
        } catch (err) {
          console.error(err);
          notify(`Failed to import pipeline: ${err.message || 'invalid format'}`, 'error');
        }
      };
      reader.readAsText(file);
    };
    input.click();
  }, [setPipeline, notify]);

  /* ------------------ Settings from the inspector ------------ */

  const [pendingSettings, setPendingSettings] = useState(null); // { id, settings } of a local stage, until applied

  const changeSettings = useCallback((settings) => {
    if (!selected) return;
    if (saved) {
      setDefinition((d) => ({
        ...d,
        document: { ...d.document, nodes: d.document.nodes.map((n) => (n.id === selected.id ? { ...n, settings } : n)) },
      }));
      setDefinitionDirty(true);
    } else {
      setPendingSettings({ id: selected.id, settings });
    }
  }, [selected, saved]);

  // A local stage's job was registered with its settings: applying new ones registers the job again.
  const applySettings = useCallback(async () => {
    if (!pendingSettings) return;
    const stage = pipeline.find((s) => s.id === pendingSettings.id);
    if (!stage) return;
    const [fresh] = await rehydrateJobs([{ ...stage, config: pendingSettings.settings }]);
    setPipeline((prev) => prev.map((s) => (s.id === fresh.id ? fresh : s)));
    setPendingSettings(null);
    notify(fresh.jobId ? `${stage.name} updated` : `${stage.name}: ${fresh.error}`, fresh.jobId ? 'success' : 'error');
  }, [pendingSettings, pipeline, setPipeline, notify]);

  const saveDefinition = useCallback(async () => {
    try {
      // A step added on the canvas has no position yet: the saved document needs one, as the canvas places it.
      const placed = placeNodes(definition.document.nodes.map((n) => ({ id: n.id, position: n.position || null })), definition.document.edges);
      const document = { ...definition.document, nodes: definition.document.nodes.map((n, i) => ({ ...n, position: n.position || placed[i].position })) };
      const next = await builderApi.saveDefinition({ ...definition, document });
      setDefinition(next);
      setDefinitionDirty(false);
      notify('Pipeline saved', 'success');
      return next;
    } catch (err) {
      notify(`Could not save: ${err.message}`, 'error');
      return null;
    }
  }, [definition, notify]);

  /* ------------------ Arrows drawn on the canvas ------------- */

  // An arrow from one step to another: a saved pipeline gets an edge in its document; a local pipeline gets the
  // target's input set to the source's output (its job is registered again). A refused arrow says why.
  const connectSteps = useCallback(async (source, target) => {
    if (isRunning) {
      notify('Wait for the run to finish before changing the pipeline.', 'warning');
      return;
    }
    const stages = saved
      ? definition.document.nodes.map((n) => ({ id: n.id, type: n.type, name: n.name || n.id, config: n.settings || {} }))
      : pipeline;
    const plan = planConnection({ source, target, stages, edges, defs: STAGE_DEFINITIONS });
    if (!plan.ok) {
      notify(plan.message, 'warning');
      return;
    }
    const from = stages.find((s) => s.id === source);
    const to = stages.find((s) => s.id === target);
    if (plan.orderOnly && !saved) {
      notify(`${from.name} hands ${to.name} no data, so this arrow only orders the steps: save the pipeline first, then draw it.`, 'warning');
      return;
    }
    if (plan.orderOnly) {
      setDefinition((d) => ({ ...d, document: { ...d.document, edges: [...d.document.edges, { source, target }] } }));
      setDefinitionDirty(true);
      notify(`${to.name} now runs after ${from.name}. Set its "Run only if" (e.g. ${from.name}'s pass criteria) and save the pipeline.`, 'success');
      return;
    }
    if (saved) {
      setDefinition((d) => ({ ...d, document: { ...d.document, edges: [...d.document.edges, { source, target }] } }));
      setDefinitionDirty(true);
      notify(`${from.name} now feeds ${to.name}. Save the pipeline to keep it.`, 'success');
      return;
    }
    const [fresh] = await rehydrateJobs([{ ...to, config: { ...to.config, [plan.field.key]: plan.value } }]);
    setPipeline((prev) => prev.map((s) => (s.id === fresh.id ? fresh : s)));
    notify(fresh.jobId ? `${from.name} now feeds ${to.name} (${plan.field.label})` : `${to.name}: ${fresh.error}`, fresh.jobId ? 'success' : 'error');
  }, [isRunning, saved, definition, pipeline, edges, setPipeline, notify]);

  // Removing an arrow: a saved pipeline drops the edge; in a local pipeline the arrow is the target's input, so say where to clear it.
  const disconnectSteps = useCallback((source, target) => {
    if (isRunning) {
      notify('Wait for the run to finish before changing the pipeline.', 'warning');
      return;
    }
    if (!saved) {
      notify('This arrow is the input of the step it points to. Clear that input in the step\'s settings to remove it.', 'info');
      return;
    }
    setDefinition((d) => ({ ...d, document: { ...d.document, edges: d.document.edges.filter((e) => !(e.source === source && e.target === target)) } }));
    setDefinitionDirty(true);
    notify('Arrow removed. Save the pipeline to keep it.', 'success');
  }, [isRunning, saved, notify]);

  /* ------------------ Single-stage execution ----------------- */

  /**
   * Dispatch a single stage. Returns Promise<boolean> where `true`
   * means the execution was successfully kicked off (not that it finished).
   */
  const handleRunStage = useCallback(
    async (stageId) => {
      const stage = pipeline.find((s) => s.id === stageId);
      if (!stage) return false;

      const gate = canRunStageUtil(stage, pipeline);
      if (!gate.ok) {
        notify(gate.reason, 'warning');
        return false;
      }
      if (!runStage) {
        notify('Stage execution is not wired up', 'error');
        return false;
      }

      const result = await runStage(stageId);
      if (result?.ok) {
        notify(`${stage.name} started`, 'success');
        return true;
      }
      notify(result?.reason || `${stage.name} failed to start`, 'error');
      return false;
    },
    [pipeline, runStage, notify]
  );

  /* ---------------- Run all downstream of X ------------------ */

  const handleRunDownstreamOf = useCallback(
    (startStageId) => {
      if (cascadeActive) {
        notify(`A cascade is already running (${runQueue.length} stage${runQueue.length > 1 ? 's' : ''} remaining)`, 'warning');
        return;
      }

      const closure = getDownstreamClosure(startStageId, pipeline);
      const levels = getStageLevels(pipeline);

      // Sort the closure by dependency level so upstream runs before downstream.
      const ordered = pipeline
        .filter((s) => closure.has(s.id))
        .sort((a, b) => (levels[a.id] ?? 0) - (levels[b.id] ?? 0));

      if (ordered.length === 0) {
        notify('Nothing to run', 'info');
        return;
      }
      if (!runStage) {
        notify('Stage execution is not wired up', 'error');
        return;
      }

      const startName = pipeline.find((s) => s.id === startStageId)?.name ?? startStageId;
      notify(`Cascade starting from ${startName}: ${ordered.length} stage${ordered.length > 1 ? 's' : ''} queued`, 'info');

      dispatchedRef.current.clear();
      setRunQueue(ordered.map((s) => s.id));
    },
    [pipeline, runQueue.length, cascadeActive, runStage, notify]
  );

  /* ---------------- Cascade drainer -------------------------- */

  useEffect(() => {
    if (runQueue.length === 0) {
      dispatchedRef.current.clear();
      return;
    }

    const nextId = runQueue[0];
    const stage = pipeline.find((s) => s.id === nextId);

    // Stage disappeared (removed mid-cascade) → drop it and continue.
    if (!stage) {
      setRunQueue((q) => q.slice(1));
      return;
    }
    // Already finished → advance.
    if (stage.status === 'completed') {
      setRunQueue((q) => q.slice(1));
      return;
    }
    // Still running → wait for the next WebSocket status update.
    if (stage.status === 'running') return;
    // Failed → abort the cascade; user must fix and restart.
    if (stage.status === 'failed') {
      notify(`Cascade aborted: ${stage.name} failed${stage.error ? ` — ${stage.error}` : ''}`, 'error');
      setRunQueue([]);
      return;
    }

    // Pending → dispatch, but only once per stage (StrictMode guard).
    if (dispatchedRef.current.has(nextId)) return;
    dispatchedRef.current.add(nextId);

    (async () => {
      const ok = await handleRunStage(nextId);
      // Gate failed or API call rejected → abort the whole cascade. On success the stage stays at the front of the
      // queue until a WebSocket `execution_update` flips it to 'running' then 'completed'.
      if (!ok) setRunQueue([]);
    })();
  }, [runQueue, pipeline, handleRunStage, notify]);

  /* --------------------------- Run gate ---------------------- */

  const [checking, setChecking] = useState(false);
  const plural = (n) => `${n} problem${n > 1 ? 's' : ''}`;

  const handleRunGuarded = useCallback(async () => {
    if (!saved && cascadeActive) {
      notify('A cascade is already running', 'warning');
      return;
    }
    const blocking = localProblems.filter((p) => p.severity === 'error');
    if (blocking.length) {
      setDockTab('problems');
      notify(`Cannot run: ${plural(blocking.length)} (see Problems)`, 'error');
      return;
    }
    // The server checks the run before it starts it: a pipeline it would refuse is not sent (ISS-0538).
    setChecking(true);
    let refused = [];
    try {
      refused = await validateOnServer();
    } catch (err) {
      // The check itself failed (server unreachable): run anyway, /execute checks the same and refuses with the reason.
      notify(`Could not check the pipeline before running: ${errorText(err)}`, 'warning');
    }
    if (refused.length) {
      setChecking(false);
      setDockTab('problems');
      notify(`Cannot run: ${plural(refused.length)} (see Problems)`, 'error');
      return;
    }
    // A run the server refuses says why in the log: show it.
    try {
      const result = saved
        ? await runSaved({ definition, dirty: definitionDirty, save: saveDefinition, run: onRunSaved })
        : await onRun();
      if (result && !result.ok) setDockTab('log');
    } finally {
      setChecking(false);
    }
  }, [saved, definition, definitionDirty, saveDefinition, onRunSaved, localProblems, validateOnServer, onRun, notify, cascadeActive]);

  const handleValidate = useCallback(async () => {
    setDockTab('problems');
    setChecking(true);
    let found;
    try {
      found = [...localProblems, ...(await validateOnServer())];
    } catch (err) {
      notify(`Could not validate: ${errorText(err)}`, 'error');
      return;
    } finally {
      setChecking(false);
    }
    notify(found.length ? `${plural(found.length)} found` : 'No problems found', found.length ? 'warning' : 'success');
  }, [localProblems, validateOnServer, notify]);

  const handleControl = useCallback(async (action) => {
    const id = run?.execution_id;
    if (!id) return;
    try {
      await apiService.controlExecution(id, action);
      notify(`${action === 'pause' ? 'Pause' : 'Stop'} requested`, 'warning');
    } catch (err) {
      notify(err?.detail || err?.message || `Could not ${action}`, 'error');
    }
  }, [run, notify]);

  const pendingProblems = pendingRemoval
    ? pendingRemoval.invalidStages.length + pendingRemoval.brokenRefs.length
    : 0;

  const selectedStage = !saved && selected ? pipeline.find((s) => s.id === selected.id) : null;
  const stageGate = selectedStage ? canRunStageUtil(selectedStage, pipeline) : { ok: false };
  const stageActions = selectedStage && !runActive && !cascadeActive && (
    <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
      {pendingSettings?.id === selectedStage.id && <Button variant="contained" onClick={applySettings}>Apply changes</Button>}
      <Can action="write" what="run a stage"><Button variant="outlined" disabled={!stageGate.ok} title={stageGate.ok ? 'Run this stage only' : stageGate.reason} onClick={() => handleRunStage(selectedStage.id)}>
        {selectedStage.status === 'completed' ? 'Re-run stage' : 'Run stage'}
      </Button></Can>
      <Can action="write" what="run a stage"><Button variant="outlined" title="Run this stage and every downstream stage in dependency order" onClick={() => handleRunDownstreamOf(selectedStage.id)}>Run from here</Button></Can>
      <ActionButton icon={DeleteOutlineOutlined} label="Remove" color="error" onClick={() => handleRemove(selectedStage.id)}/>
    </Box>
  );
  const savedActions = saved && selected && !runActive && (
    <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
      <Can action="write" what="save a pipeline"><ActionButton icon={DeleteOutlineOutlined} label="Remove" color="error" onClick={() => performRemove(selected.id)}/></Can>
    </Box>
  );
  const inspectorNode = selected && pendingSettings?.id === selected.id ? { ...selected, settings: pendingSettings.settings } : selected;

  // What can feed each input of the selected step (another step's output of a kind the input accepts, or an uploaded
  // dataset), and the columns of the data it reads, followed along the arrows when its data input is empty.
  const dataStages = saved ? savedStages : pipeline;
  const datasets = useUploadedDatasets();
  const dataSourceOfStep = (id) => wiring.data?.[id]?.find((i) => DATA_INPUT_KEYS.includes(i.field) && i.source_id)?.source_id || null;
  const inputColumns = useInputColumns(dataStages, inspectorNode?.settings || {}, datasets, { sourceOf: dataSourceOfStep, stepId: inspectorNode?.id || null });
  const inputChoices = (fieldKey) => {
    const def = defOf(selected?.type);
    const field = [...(def?.fields || []), ...(def?.advancedFields || [])].find((f) => f.key === fieldKey);
    const accept = field?.accept || [];
    const fromSteps = getAvailableArtifacts(dataStages)
      .filter((a) => a.stageId !== selected?.id && (!accept.length || accept.includes(a.kind)))
      .map((a) => ({ value: a.value, label: `${a.stageName} · ${a.outputLabel}`, group: 'Steps' }));
    const takesData = !accept.length || accept.some((k) => k === 'raw_data' || k === 'clean_data');
    const fromDatasets = takesData ? datasets.map((d) => ({ value: d.path, label: d.name, group: 'Uploaded datasets' })) : [];
    return [...fromSteps, ...fromDatasets];
  };

  /* --------------------------- Render ------------------------ */

  if (assistant) {
    const canvasNodes = [...nodes.map((n) => ({ ...n, kind: 'stage' })), ...drafts.nodes];
    return (
      <Box sx={{ ...fullBleedSx, flexDirection: 'column' }}>
        <BuilderToolbar
          title="Pipeline Canvas"
          subtitle={conversation?.title || 'Assistant'}
          onValidate={handleValidate}
          onRun={handleRunGuarded}
          checking={checking}
          runDisabled={pipeline.length === 0 || isRunning || cascadeActive || checking}
          runIcon={false}
        />
        {drafts.nodes.length > 0 && (
          <Box role="status" sx={{ display: 'flex', alignItems: 'center', gap: '10px', p: '8px 16px', bgcolor: 'assistant.tint', borderBottom: 1, borderColor: 'assistant.border', fontSize: 12 }}>
            <DesignIcon name="sparkles" size={15} color="assistant.mark" />
            <Box component="span" sx={{ flexGrow: 1 }}><b>{`Assistant drafted ${drafts.nodes.length} steps.`}</b> Nothing changes until you apply them.</Box>
            <Button variant="outlined" onClick={() => decide(draft, { status: 'discarded', applied_step_ids: draft.applied_step_ids || [] })} sx={smallButtonSx}>Discard</Button>
            <Button variant="contained" onClick={applyDraft} sx={smallButtonSx}>Apply All</Button>
          </Box>
        )}
        <Box sx={{ flexGrow: 1, position: 'relative', minHeight: 520, display: 'flex' }}>
          <PipelineVisualizer nodes={canvasNodes} edges={[...edges, ...drafts.edges]} selectedId={null} origin={{ x: 0, y: 0 }} dots="graph.diffDot" />
          <Box sx={{
            position: 'absolute', left: 20, bottom: 16, fontSize: 12, color: 'text.secondary', lineHeight: 'normal',
            bgcolor: (t) => alpha(t.palette.background.paper, 0.92), border: 1, borderColor: 'divider', borderRadius: '6px', p: '5px 10px',
          }}
          >
            Dashed = draft from the assistant · solid = in your pipeline
          </Box>
        </Box>
        <AssistantChat messages={messages} busy={assistantBusy} onSend={sendToAssistant} onAccept={acceptStep} onApplyFix={applyFix} />
      </Box>
    );
  }

  // A recipe seeded from the saved pipeline (its Training step, graph, dataset and other stages); it is its own afterwards.
  const createRecipe = async () => {
    const name = await confirm({
      title: 'Create a recipe from this pipeline',
      message: `Starts from the Training step, the model graph and dataset, and the settings of the other steps in ${definition.name}.`
        + (definitionDirty ? ' Unsaved changes are not included; save first to include them.' : ''),
      input: { label: 'Recipe name', value: `${definition.name} recipe` }, confirmLabel: 'Create',
    });
    if (!name) return;
    try {
      const created = await createRecipeFromPipeline(name, definition.id);
      navigate(`/recipes/${encodeURIComponent(created.id)}`);
    } catch (err) {
      notify(`Could not create the recipe: ${err.message}`, 'error');
    }
  };

  return (
    // Under `md` the palette, the canvas with its dock and the inspector stack, and the page scrolls.
    <Box sx={{ ...fullBleedSx, flexWrap: 'nowrap', flexDirection: { xs: 'column', md: 'row' }, height: { xs: 'auto', md: fullBleedSx.height } }}>
      {confirmDialog}
      <BuilderToolbar
        title={saved ? definition.name : 'Pipeline Canvas'}
        discussion={saved ? { target: { kind: 'pipeline', id: definition.id }, label: `Pipeline ${definition.name}` } : null}
        subtitle={saved ? `Pipeline · edited ${formatAgo(definition.updated_at, now)}` : `${pipeline.length} step${pipeline.length === 1 ? '' : 's'} · not saved`}
        view={saved ? view : null}
        onView={setView}
        run={run}
        cascadeRemaining={runQueue.length}
        canControl={Boolean(run?.execution_id)}
        onPause={() => handleControl('pause')}
        onStop={() => handleControl('stop')}
        dirty={saved && definitionDirty}
        onSave={saveDefinition}
        onValidate={handleValidate}
        onRun={handleRunGuarded}
        checking={checking}
        runDisabled={checking || (saved ? definition.document.nodes.length === 0 : pipeline.length === 0 || isRunning || cascadeActive)}
        onAssistant={saved ? null : () => openAssistant(true)}
      >
        <Button variant="outlined" onClick={() => setBrowsing(true)}>Saved Pipelines…</Button>
        {saved && <Can action="write" what="save a pipeline"><Button variant="outlined" onClick={() => setRepeating(true)}>Repeat…</Button></Can>}
        {saved && <Can action="write" what="create a recipe"><ActionButton icon={ScienceOutlined} label="Create recipe…" title="Create a recipe from this pipeline" onClick={createRecipe} /></Can>}
      </BuilderToolbar>
      {repeating && saved && (
        <RepeatDialog repeats={definition.document.repeats || []} nodes={definition.document.nodes.map((n) => ({ id: n.id, name: n.name || n.id }))}
          conditions={repeatConditions} onChange={setRepeats} onClose={() => setRepeating(false)} />
      )}
      {savedPipelines}

      <PaletteSheet label="Add a stage…">
        {(close) => <StagePalette onPick={(type) => { close(); pickStage(type); }} onPlanned={(item) => notify(`${item.label}: ${item.note}`, 'info')} />}
      </PaletteSheet>

      <Box sx={{ flex: { xs: 'none', md: '999 1 420px' }, height: { xs: `calc(var(--page-height) * ${selected || adding ? 0.6 : 0.9})`, md: 'auto' }, minHeight: { xs: 400, md: 0 }, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
        {view === 'code' && saved ? (
          <Box sx={{ flexGrow: 1, overflow: 'auto', p: '14px 16px' }}>
            <CodeBlock code={code ?? 'Loading…'} />
          </Box>
        ) : (
          <>
            <PipelineVisualizer nodes={nodes} edges={[...edges, ...impliedEdges]} selectedId={effectiveSelected} onConnect={connectSteps} onDisconnect={disconnectSteps} onNodeMove={moveStep} centerRef={centerRef} onNodeClick={(id) => { setAdding(null); setSelectedId(id); }}
              onPaneClick={() => { setSelectedId(null); setDismissedRunId(runningId); }} />
            {!saved && (
              <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1, px: '14px', py: '6px', borderTop: 1, borderColor: 'divider', alignItems: 'center' }}>
                <Typography sx={{ fontSize: 12, color: 'text.secondary', flex: '1 1 160px' }}>{pipeline.length ? 'Builder pipeline' : 'Pick a stage to start a pipeline.'}</Typography>
                <Can action="write" what="save a pipeline"><Button size="small" onClick={onSave} disabled={!pipeline.length}>Save to history</Button></Can>
                <ActionButton icon={FileDownloadOutlined} label="Export" onClick={handleExport} disabled={!pipeline.length}/>
                <Button size="small" onClick={handleImport}>Import</Button>
                <Button size="small" color="error" onClick={handleClearAll} disabled={!pipeline.length}>Clear</Button>
              </Box>
            )}
          </>
        )}
        <BuilderDock tab={dockTab} onTab={setDockTab} logLines={logLines} problems={problems} liveLabel={liveLabel} onOpenRuns={onOpenRuns} />
      </Box>

      {/* No step selected (a click on the canvas background) and nothing being added: the inspector is not shown. */}
      {(selected || adding) && (
      <StageInspector
        node={inspectorNode}
        def={selected ? defOf(selected.type) : null}
        wired={wired}
        inputChoices={inputChoices}
        inputColumns={inputColumns.columns}
        conditionChoices={gateChoices}
        resources={selected?.run?.resources}
        runId={saved ? definition.latest_run?.execution_id || null : executionId || null}
        onSelect={(id) => setSelectedId(id)}
        onChange={changeSettings}
        actions={saved ? savedActions : stageActions}
      >
        {adding && (
          <StageBuilderPanel
            key={adding.type}
            type={adding.type}
            initialConfig={adding.config}
            pipeline={saved ? savedStages : pipeline}
            registerJob={!saved}
            onAdd={handleAdd}
            onCancel={() => setAdding(null)}
            isRunning={isRunning || cascadeActive}
            notify={notify}
          />
        )}
      </StageInspector>
      )}

      {/* Removal confirmation dialog */}
      <Dialog open={!!pendingRemoval} onClose={cancelRemove} maxWidth="sm" fullWidth>
        <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <WarningIcon color="warning" />
          Removing this stage will break the pipeline
        </DialogTitle>
        <DialogContent>
          <DialogContentText sx={{ mb: 2 }}>
            Removing <strong>{pendingRemoval?.stageName}</strong> will leave{' '}
            {pendingProblems === 1 ? 'this issue' : 'these issues'}:
          </DialogContentText>
          {pendingRemoval?.invalidStages.length > 0 && (
            <>
              <Typography variant="subtitle2" sx={{ mt: 1, mb: 0.5 }}>Missing prerequisites</Typography>
              <List dense sx={{ bgcolor: 'action.hover', borderRadius: 1 }}>
                {pendingRemoval.invalidStages.map(({ stage, missing }) => (
                  <ListItem key={stage.id}>
                    <ListItemText primary={stage.name} secondary={`needs ${describeMissing(missing)}`} slotProps={{
                      primary: { sx: { fontWeight: 600 } }
                    }} />
                  </ListItem>
                ))}
              </List>
            </>
          )}
          {pendingRemoval?.brokenRefs.length > 0 && (
            <>
              <Typography variant="subtitle2" sx={{ mt: 2, mb: 0.5 }}>Broken references</Typography>
              <List dense sx={{ bgcolor: 'action.hover', borderRadius: 1 }}>
                {pendingRemoval.brokenRefs.map(({ stage, fieldLabel }, i) => (
                  <ListItem key={`${stage.id}-${i}`}>
                    <ListItemText primary={stage.name} secondary={`"${fieldLabel}" points to a removed output`} slotProps={{
                      primary: { sx: { fontWeight: 600 } }
                    }} />
                  </ListItem>
                ))}
              </List>
            </>
          )}
          <Alert severity="info" sx={{ mt: 2 }}>
            You can continue, but you'll need to fix {pendingProblems === 1 ? 'this' : 'these'} before the pipeline will run successfully.
          </Alert>
        </DialogContent>
        <DialogActions>
          <Button onClick={cancelRemove}>Cancel</Button>
          <Button onClick={confirmRemove} color="warning" variant="contained" autoFocus>Remove anyway</Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};
