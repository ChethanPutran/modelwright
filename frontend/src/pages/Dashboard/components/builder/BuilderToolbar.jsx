// The pipeline canvas's toolbar (Workspace design): the pipeline's name and when it was edited, the Canvas / Code
// switcher, the running run's step and time with pause and stop, Validate and Run. Rendered into the window toolbar.
import { Box, Button } from '@mui/material';
import { DesignIcon, PageHeading, SegmentedControl } from '../../../../components/ui';
import DiscussionButton from '../../../../components/collaboration/DiscussionButton';
import Can from '../../../../components/ui/Can.jsx';

const VIEWS = [{ id: 'canvas', label: 'Canvas' }, { id: 'code', label: 'Code' }];
const FILLED = { fill: 'currentColor', stroke: 'none' };
const ICON_BUTTON_SX = { width: 32, p: 0 };

function RunChip({ run, cascadeRemaining }) {
  const text = cascadeRemaining
    ? `Cascade · ${cascadeRemaining} remaining`
    : [run.status === 'running' ? 'Running' : run.status.charAt(0).toUpperCase() + run.status.slice(1), `step ${run.step} of ${run.steps}`, run.elapsed]
      .filter(Boolean).join(' · ');
  return (
    <Box role="status" sx={{
      display: 'flex', alignItems: 'center', gap: '8px', fontSize: 12, lineHeight: 'normal', color: 'info.main',
      bgcolor: 'home.selectedTint', p: '4px 10px', borderRadius: '6px', whiteSpace: 'nowrap',
    }}
    >
      <Box component="span" sx={{ width: 8, height: 8, borderRadius: '50%', bgcolor: 'primary.main', flexShrink: 0 }} />
      {text}
    </Box>
  );
}

export default function BuilderToolbar({
  title, subtitle, view, onView, run, cascadeRemaining = 0, canControl, onPause, onStop, dirty, onSave,
  onValidate, onRun, runDisabled, checking = false, runIcon = true, onAssistant, discussion = null, children,
}) {
  const active = run?.status === 'running' || cascadeRemaining > 0;
  return (
    <PageHeading
      title={title}
      subtitle={subtitle}
      beside={view ? <SegmentedControl variant="plain" ariaLabel="View" value={view} options={VIEWS} onChange={onView} sx={{ ml: '14px' }} /> : null}
    >
      <Box sx={{ display: 'flex', flexWrap: { xs: 'wrap', sm: 'nowrap' }, alignItems: 'center', gap: '12px' }}>
        {children}
        {active && <RunChip run={run || {}} cascadeRemaining={cascadeRemaining} />}
        {active && canControl && (
          <>
            <Can action="write" what="pause a run"><Button variant="outlined" aria-label="Pause run" onClick={onPause} sx={ICON_BUTTON_SX}>
              <DesignIcon name="pauseFilled" size={12} sx={FILLED} />
            </Button></Can>
            <Can action="write" what="stop a run"><Button variant="outlined" aria-label="Stop run" onClick={onStop} sx={ICON_BUTTON_SX}>
              <DesignIcon name="stopFilled" size={12} sx={FILLED} />
            </Button></Can>
          </>
        )}
        {dirty && <Can action="write" what="save a pipeline"><Button variant="outlined" onClick={onSave}>Save</Button></Can>}
        {discussion && <DiscussionButton target={discussion.target} label={discussion.label} />}
        {onAssistant && (
          <Can action="write" what="use the assistant"><Button variant="outlined" onClick={onAssistant} sx={{ gap: '6px' }}>
            <DesignIcon name="sparkle" size={13} color="assistant.mark" />
            Assistant
          </Button></Can>
        )}
        <Button variant="outlined" onClick={onValidate} disabled={checking}>{checking ? 'Checking…' : 'Validate'}</Button>
        <Can action="write" what="run a pipeline"><Button variant="contained" onClick={onRun} disabled={runDisabled} sx={{ gap: '6px' }}>
          {runIcon && <DesignIcon name="playFilled" size={11} sx={FILLED} />}
          Run
        </Button></Can>
      </Box>
    </PageHeading>
  );
}
