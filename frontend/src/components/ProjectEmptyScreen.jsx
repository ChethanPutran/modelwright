// A screen of the current project that has nothing in it yet (EmptyStates design): the toolbar heading `title` with
// the project's name and state, the centred empty state of `area` (`art`, or the area's icon), and below it the band
// "Other empty states in this project" with a card for each other area that is empty as well. Copy and buttons come
// from the backend (useProjectEmptyStates); a button opens its target's screen, unless `onAction` (target → function)
// handles it on this screen (e.g. Upload… on Datasets opens the file picker). `toolbar` goes with the toolbar actions;
// `children` (a progress bar, a notice) go above the empty state.
import { Children } from 'react';
import { Alert, Box } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { EmptyState, PageHeading, flowingBleedSx } from './ui';
import useProjectEmptyStates from '../hooks/useProjectEmptyStates';
import { emptyStatePath } from '../navigation/objectRoutes';

// The icon of an area's card (design icon names).
const AREA_ICON = { runs: 'runs', datasets: 'database', models: 'models', deployments: 'rocket' };

export default function ProjectEmptyScreen({ area, title, art, toolbar, onAction = {}, children }) {
  const navigate = useNavigate();
  const { project, current, others, error } = useProjectEmptyStates(area);
  const buttons = (copy, local) => copy.actions.map((a) => ({
    label: a.label,
    primary: a.primary,
    onClick: (local && onAction[a.target]) || (() => { const path = emptyStatePath(a.target); if (path) navigate(path); }),
  }));
  const notices = Children.toArray(children);
  const subtitle = project ? [project.name, project.label].filter(Boolean).join(' · ') : null;

  return (
    <Box sx={{ ...flowingBleedSx, flexDirection: 'column', bgcolor: 'background.paper' }}>
      <PageHeading title={title} subtitle={subtitle}>
        {toolbar}
      </PageHeading>
      {(error || notices.length > 0) && (
        <Box sx={{ m: '18px 20px 0', display: 'flex', flexDirection: 'column', gap: '10px' }}>
          {error && <Alert severity="error">{error}</Alert>}
          {notices}
        </Box>
      )}
      {current && (
        <EmptyState art={art} icon={art ? null : AREA_ICON[area]} title={current.title} description={current.description}
                    actions={buttons(current, true)} hint={current.cli_command} />
      )}
      {others.length > 0 && (
        <Box component="section" aria-label="Other empty states in this project"
             sx={{ borderTop: 1, borderColor: 'divider', p: '16px 20px 20px', display: 'flex', flexDirection: 'column', gap: '10px', bgcolor: 'background.inspector' }}>
          <Box component="span" sx={{ fontSize: 12, fontWeight: 600, color: 'text.secondary' }}>Other empty states in this project</Box>
          <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', sm: 'repeat(3, minmax(0, 1fr))' }, gap: '14px' }}>
            {others.map((copy) => (
              <EmptyState key={copy.area} variant="card" icon={AREA_ICON[copy.area]} title={copy.title}
                          description={copy.description} actions={buttons(copy, false)} />
            ))}
          </Box>
        </Box>
      )}
    </Box>
  );
}
