// Projects are workspaces (ISS-0057): runs, datasets, models, graphs and artifacts stay inside the one that made them.
// The projects home (redesign screen "Main") starts a project from a template and lists the existing ones with their
// last run, run and artifact counts and last change; a browser that has not opened a project yet starts here.
import { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Alert, Box, ButtonBase, CircularProgress, IconButton, InputBase, Tooltip, Typography } from '@mui/material';
import { DeleteOutlineOutlined as DeleteIcon, Edit as EditIcon } from '@mui/icons-material';
import { apiService } from '../../services/api';
import {
  DEFAULT_PROJECT, getProjectId, isDefaultProject, isProjectChosen, newProjectStart, notifyProjectsChanged, openProject, orderProjects, projectLabel,
} from '../../services/project.js';
import ProjectDialog from '../../components/ProjectDialog.jsx';
import { DesignIcon, SegmentedControl, ToolbarActions, useConfirm } from '../../components/ui';
import PageHeading from '../../components/ui/PageHeading';
import { scrollRowsSx } from '../../components/ui/tableStyles';
import { formatModified } from '../../utils/format';
import { markShownThisSession, shouldOpenOnboarding, wasShownThisSession } from '../../services/onboarding';
import { getChecklist } from '../Onboarding/api';

const errorText = (err) => err?.detail || err?.message || String(err);
// Picture and colour for the icon keys the backend's templates name (GET /projects/templates; presentation only).
const TEMPLATE_ICONS = {
  canvas: ['plusSquare', 'primary.main'],
  image: ['imageFrame', 'home.iconPurple'],
  table: ['tableGrid', 'home.iconOrange'],
  text: ['textLines', 'switchOn'],
};
const COLUMNS = '2.2fr 1.4fr 1fr 1fr 1fr 64px'; // the last: rename / delete
const RUN_LOOK = {
  running: ['Running', 'info.main'], pending: ['Queued', 'text.secondary'], paused: ['Paused', 'text.secondary'],
  completed: ['Completed', 'success.main'], failed: ['Failed', 'error.main'], cancelled: ['Stopped', 'text.secondary'],
  interrupted: ['Interrupted', 'warning.main'],
};

const TemplateCard = ({ template, first, onClick }) => {
  const [icon, color] = TEMPLATE_ICONS[template.icon] || TEMPLATE_ICONS.canvas;
  return (
    <ButtonBase
      component="div"
      onClick={onClick}
      aria-label={`New project: ${template.label}`}
      sx={{
        display: 'flex', flexDirection: 'column', alignItems: 'flex-start', justifyContent: 'flex-start', textAlign: 'left',
        gap: '10px', p: '16px', borderRadius: '10px', border: 1, borderColor: 'divider',
        bgcolor: first ? 'background.listPane' : 'background.paper', '&:hover': { borderColor: 'primary.main' },
      }}
    >
      <DesignIcon name={icon} size={22} color={color} sx={{ strokeLinecap: 'butt', strokeLinejoin: 'miter' }} />
      <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{template.label}</Typography>
      <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 1.4 }}>{template.description}</Typography>
    </ButtonBase>
  );
};

// "● Running · Fine-tune 64%", "● Failed · Train", "● Completed"; '—' before the first run.
function lastRunText(run) {
  if (!run) return ['—', 'text.secondary'];
  const [label, color] = RUN_LOOK[run.status] || [run.status, 'text.secondary'];
  const step = run.status === 'failed' ? run.failed_step : run.current_step;
  const pct = run.status === 'running' && typeof run.progress === 'number' ? ` ${Math.round(run.progress * 100)}%` : '';
  return [`● ${label}${step ? ` · ${step}${pct}` : ''}`, color];
}

// Rename and delete for the projects the caller administers (not the default one). Always shown, faint until the row
// or tile is hovered or focused, so the actions are discoverable without hovering first.
function ProjectActions({ project, onEdit, onDelete, sx }) {
  if (project.role !== 'admin' || project.id === DEFAULT_PROJECT) return null;
  return (
    <Box className="row-actions" onClick={(e) => e.stopPropagation()}
      sx={{ display: 'flex', gap: 0.5, opacity: 0.55, '@media (hover: none)': { opacity: 1 }, transition: 'opacity 120ms', borderRadius: '6px', ...sx }}>
      <Tooltip title="Rename">
        <IconButton size="small" color="inherit" sx={{ p: '3px' }} aria-label={`Rename ${project.name}`} onClick={() => onEdit(project)}><EditIcon fontSize="small" /></IconButton>
      </Tooltip>
      <Tooltip title="Delete (only when empty)">
        <IconButton size="small" color="inherit" sx={{ p: '3px' }} aria-label={`Delete ${project.name}`} onClick={() => onDelete(project)}><DeleteIcon fontSize="small" /></IconButton>
      </Tooltip>
    </Box>
  );
}
const revealActions = { '&:hover .row-actions, &:focus-within .row-actions': { opacity: 1 } };

function ProjectRow({ project, current, last, onEdit, onDelete }) {
  const isDefault = isDefaultProject(project);
  const stats = project.stats;
  const [runText, runColor] = lastRunText(stats?.last_run);
  const faint = current ? 'inherit' : 'text.secondary';
  return (
    <ButtonBase
      component="div"
      onClick={() => openProject(project.id)}
      aria-label={`Open ${project.name}`}
      aria-current={current ? 'true' : undefined}
      sx={{
        position: 'relative', display: 'grid', gridTemplateColumns: COLUMNS, alignItems: 'center', justifyContent: 'stretch',
        textAlign: 'left', p: '10px 16px', fontSize: 13, lineHeight: 'normal',
        bgcolor: current ? 'primary.fill' : 'transparent', color: current ? 'primary.contrastText' : 'text.primary',
        borderBottom: current || last ? 0 : 1, borderColor: 'gridline', ...revealActions,
      }}
    >
      <Box component="span" sx={{ fontWeight: current ? 600 : 500, color: isDefault && !current ? 'text.secondary' : 'inherit', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
        {projectLabel(project)}
      </Box>
      <Box component="span" sx={{ color: current ? 'inherit' : isDefault ? 'text.secondary' : runColor }}>{runText}</Box>
      <span>{stats ? stats.runs : '—'}</span>
      <span>{stats ? stats.artifacts : '—'}</span>
      <Box component="span" sx={{ color: faint }}>{formatModified(stats?.modified_at || project.created_at)}</Box>
      <Box component="span" sx={{ display: 'flex', justifyContent: 'flex-end' }}>
        <ProjectActions project={project} onEdit={onEdit} onDelete={onDelete} />
      </Box>
    </ButtonBase>
  );
}

function ProjectTile({ project, current, onEdit, onDelete }) {
  const [runText, runColor] = lastRunText(project.stats?.last_run);
  return (
    <ButtonBase
      component="div"
      onClick={() => openProject(project.id)}
      aria-label={`Open ${project.name}`}
      sx={{
        position: 'relative', display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: '6px', p: '14px 16px', borderRadius: '10px',
        border: current ? 2 : 1, borderColor: current ? 'primary.main' : 'divider', textAlign: 'left', lineHeight: 'normal', ...revealActions,
      }}
    >
      <ProjectActions project={project} onEdit={onEdit} onDelete={onDelete} sx={{ position: 'absolute', right: 6, top: 6 }} />
      <Typography sx={{ fontSize: 13, fontWeight: 600, lineHeight: 'normal' }}>{project.name}</Typography>
      <Typography sx={{ fontSize: 12, color: runColor, lineHeight: 'normal' }}>{runText}</Typography>
      <Typography sx={{ fontSize: 12, color: 'text.secondary', lineHeight: 'normal' }}>
        {project.stats ? `${project.stats.runs} runs · ${project.stats.artifacts} artifacts · ` : ''}{formatModified(project.stats?.modified_at || project.created_at)}
      </Typography>
    </ButtonBase>
  );
}

export default function Projects() {
  const [projects, setProjects] = useState(null);
  const [templates, setTemplates] = useState([]);
  const [error, setError] = useState(null);
  const [query, setQuery] = useState('');
  const [view, setView] = useState('list');
  // { project } to edit, { template } (or {}) to create; ?new=1 (the onboarding checklist, the sidebar's New Project
  // button) opens the create sheet, on the starting point named by ?template= or, from the Templates gallery, the
  // pipeline template named by ?pipeline_template=.
  const [params, setParams] = useSearchParams();
  const [picked, setPicked] = useState(null);
  const linkedTemplate = params.get('template');
  const dialog = picked || (params.get('new') ? (linkedTemplate ? { template: { id: linkedTemplate } } : {}) : null);
  const setDialog = (next) => {
    setPicked(next);
    if (!next && params.get('new')) setParams({}, { replace: true });
  };
  const current = isProjectChosen() ? getProjectId() : null;

  // First run: a user without a project of their own sees the welcome page first (once a session, until skipped).
  const navigate = useNavigate();
  const linked = params.toString() !== '';
  useEffect(() => {
    if (linked || wasShownThisSession()) return undefined;
    let cancelled = false;
    getChecklist()
      .then((checklist) => {
        if (cancelled) return;
        if (shouldOpenOnboarding(checklist, { shownThisSession: wasShownThisSession() })) {
          markShownThisSession();
          navigate('/welcome', { replace: true });
        }
      })
      .catch(() => { /* no checklist: stay on the projects home */ });
    return () => { cancelled = true; };
  }, [linked, navigate]);

  const [version, setVersion] = useState(0); // bump to list again
  const load = () => { setVersion((v) => v + 1); notifyProjectsChanged(); };

  useEffect(() => {
    let cancelled = false;
    apiService.listProjects({ include: 'stats' })
      .then((list) => { if (!cancelled) { setProjects(Array.isArray(list) ? list : []); setError(null); } })
      .catch((err) => { if (!cancelled) { setError(errorText(err)); setProjects([]); } });
    return () => { cancelled = true; };
  }, [version]);

  useEffect(() => {
    let cancelled = false;
    apiService.listProjectTemplates()
      .then((list) => { if (!cancelled) setTemplates(list); })
      .catch((err) => { if (!cancelled) setError(errorText(err)); });
    return () => { cancelled = true; };
  }, []);

  const [confirm, confirmDialog] = useConfirm();
  const remove = async (project) => {
    const ok = await confirm({
      title: `Delete ${project.name}?`,
      message: 'Only an empty project can be deleted: move or delete its runs, datasets, models and graphs first.',
      confirmLabel: 'Delete', destructive: true,
    });
    if (!ok) return;
    try {
      await apiService.deleteProject(project.id);
      if (project.id === current) openProject(DEFAULT_PROJECT, '/projects');
      else load();
    } catch (err) {
      setError(errorText(err));
    }
  };

  const q = query.trim().toLowerCase();
  const ordered = orderProjects(projects)
    .filter((p) => !q || [p.name, p.description].some((s) => String(s || '').toLowerCase().includes(q)));

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '36px', maxWidth: 1112, pl: { md: '36px' }, pr: { md: '36px' }, pt: { md: '31px' } }}>
      <PageHeading title="Projects" />
      <ToolbarActions>
        <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: '6px', height: 28, px: '10px', bgcolor: 'background.note', borderRadius: '7px', width: 240, boxSizing: 'border-box', fontSize: 13, color: 'text.secondary' }}>
          <DesignIcon name="search" size={13} strokeWidth={2} sx={{ strokeLinecap: 'butt', strokeLinejoin: 'miter' }} />
          <InputBase value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search" inputProps={{ 'aria-label': 'Search projects' }}
            sx={{ flexGrow: 1, fontSize: 13, '& input': { p: 0, height: 'auto', lineHeight: 'normal' }, '& input::placeholder': { color: 'text.secondary', opacity: 1 } }} />
        </Box>
      </ToolbarActions>

      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <Typography sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary', letterSpacing: '0.02em', lineHeight: 'normal' }}>Modelwright</Typography>
        <Typography component="h1" sx={{ fontSize: 'clamp(1.375rem, 1.1rem + 1.1vw, 1.75rem)', fontWeight: 700, letterSpacing: '-0.02em', lineHeight: 'normal' }}>Start a project</Typography>
        <Typography sx={{ fontSize: 14, color: 'text.secondary', maxWidth: 620, lineHeight: 1.5 }}>
          Build, train, evaluate and deploy any kind of model: images, tables, time series or text. A project keeps its
          own pipelines, runs, datasets, models and artifacts, like a separate chat.
        </Typography>
      </Box>

      <Box sx={{ display: 'grid', gap: '12px', gridTemplateColumns: { xs: '1fr', sm: 'repeat(2, minmax(0, 1fr))', md: 'repeat(4, minmax(0, 1fr))' } }}>
        {templates.filter((t) => t.home !== false).map((t, i) => (
          <TemplateCard key={t.id} template={t} first={i === 0} onClick={() => setDialog({ template: t })} />
        ))}
      </Box>

      <Box sx={{ display: 'flex', flexDirection: 'column' }}>
        <Box sx={{ display: 'flex', alignItems: 'baseline', gap: '12px', pb: '10px' }}>
          <Typography component="h2" sx={{ fontSize: 15, fontWeight: 600, lineHeight: 'normal' }}>Recent</Typography>
          <Box sx={{ flexGrow: 1 }} />
          <SegmentedControl variant="pill" ariaLabel="View" value={view} onChange={setView}
            options={[{ id: 'list', label: 'List' }, { id: 'grid', label: 'Grid' }]}
            sx={{ gap: 0, '& > .MuiToggleButton-root': { px: '12px', fontWeight: '400 !important', color: 'text.primary' } }} />
        </Box>
        {error && <Alert severity="error" onClose={() => setError(null)} sx={{ mb: 1 }}>{error}</Alert>}
        {projects === null ? <CircularProgress size={20} /> : view === 'grid' ? (
          <Box sx={{ display: 'grid', gap: '12px', gridTemplateColumns: { xs: '1fr', md: 'repeat(3, minmax(0, 1fr))' } }}>
            {ordered.map((p) => (
              <ProjectTile key={p.id} project={p} current={p.id === current}
                onEdit={(project) => setDialog({ project })} onDelete={remove} />
            ))}
          </Box>
        ) : (
          <Box role="table" aria-label="Projects" sx={{ border: 1, borderColor: 'divider', borderRadius: '10px', ...scrollRowsSx(620) }}>
            <Box role="row" sx={{ display: 'grid', gridTemplateColumns: COLUMNS, p: '8px 16px', fontSize: 12, fontWeight: 600, lineHeight: 'normal', color: 'text.secondary', bgcolor: 'background.subtle', borderBottom: 1, borderColor: 'divider' }}>
              <span>Name</span><span>Last run</span><span>Runs</span><span>Artifacts</span><span>Modified</span><span />
            </Box>
            {ordered.map((p, i) => (
              <ProjectRow key={p.id} project={p} current={p.id === current} last={i === ordered.length - 1}
                onEdit={(project) => setDialog({ project })} onDelete={remove} />
            ))}
            {ordered.length === 0 && !error && (
              <Typography
                sx={{
                  color: "text.secondary",
                  fontSize: 13,
                  p: '10px 16px'
                }}>{q ? 'No project matches.' : 'No projects yet. Start one above.'}</Typography>
            )}
          </Box>
        )}
      </Box>

      {confirmDialog}
      {dialog && (
        <ProjectDialog
          open
          variant="sheet"
          project={dialog.project || null}
          initialTemplateId={dialog.template?.id || null}
          pipelineTemplateId={picked ? null : params.get('pipeline_template')}
          onClose={() => setDialog(null)}
          onDone={(saved, template) => {
            setDialog(null);
            if (dialog.project) load();
            else openProject(saved.id, newProjectStart(saved, template));
          }}
        />
      )}
    </Box>
  );
}
