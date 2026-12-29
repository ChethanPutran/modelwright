// One assignment: the brief, due date, starter bundle and quota; status counts; students; and the final metric of
// every submitted run against the starter's baseline.
import { Alert, Box, LinearProgress, Link, Typography } from '@mui/material';
import { Panel, StatTile } from '../../components/ui';
import HorizontalBars from '../../components/ui/HorizontalBars';
import { useApiData } from '../../hooks/useApiData';
import { formatDue } from '../../utils/format';
import { loadAssignment } from './api';
import StudentsTable from './StudentsTable';

const Fact = ({ label, children }) => (
  <>
    <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{label}</Typography>
    <Typography component="div" sx={{ fontSize: 12 }}>{children}</Typography>
  </>
);

// Whole tenths around the results, so the bars start a little before the best one (1.38 → 1.2 … 1.8).
const domain = (values) => [Math.floor(Math.min(...values) * 10) / 10 - 0.1, Math.ceil(Math.max(...values) * 10) / 10];

export default function AssignmentView({ assignmentId, onDownload }) {
  const { data, error, loading } = useApiData(() => loadAssignment(assignmentId), `assignment|${assignmentId}`);
  if (loading) return <LinearProgress />;
  if (error) return <Alert severity="error">Could not load the assignment: {error}</Alert>;

  const { assignment: a, students, results } = data;
  const st = a.stats;
  const values = results.map((r) => r.value);
  const hasBaseline = a.baseline_value !== null && a.baseline_value !== undefined;
  const [lo, hi] = domain(hasBaseline ? [...values, a.baseline_value] : values);
  const pct = st.total ? Math.round((100 * st.submitted) / st.total) : null;

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
      <Panel variant="card" sx={{ flexDirection: 'row', alignItems: 'center', gap: 2, flexWrap: 'wrap' }}>
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: '3px', flex: '1 1 360px' }}>
          <Typography sx={{ fontSize: 11, fontWeight: 600, color: 'text.secondary' }}>{a.title}</Typography>
          <Typography sx={{ fontSize: 15, fontWeight: 600 }}>{a.brief}</Typography>
          <Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{a.starting_point}</Typography>
        </Box>
        <Box sx={{ display: 'grid', gridTemplateColumns: 'auto auto', gap: '3px 12px' }}>
          <Fact label="Due">{formatDue(a.due_at)}</Fact>
          <Fact label="Starter bundle">
            {a.starter_bundle ? (
              <Link
                component="button"
                underline="none"
                onClick={() => onDownload(a.starter_bundle)}
                sx={{
                  color: "primary.dark",
                  fontSize: 12,
                  verticalAlign: 'baseline'
                }}>
                {a.starter_bundle.file_name}
              </Link>
            ) : '—'}
          </Fact>
          <Fact label="GPU quota">{`${a.gpu_quota_hours} h per student`}</Fact>
        </Box>
      </Panel>

      <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: '10px', '& > *': { flex: '1 1 140px' } }}>
        <StatTile dense label="Submitted" value={`${st.submitted} / ${st.total}`} hint={pct === null ? '' : `✓ ${pct}%`} hintColor="success.main" />
        <StatTile dense label="In progress" value={st.in_progress} hint="● working" hintColor="info.main" />
        <StatTile dense label="Not started" value={st.not_started} hint={st.reminders_sent ? '▲ reminder sent' : 'no reminder sent'} hintColor={st.reminders_sent ? 'warning.main' : undefined} />
        <StatTile
          dense label={`Best ${a.metric.label.toLowerCase()}`} value={st.best_value ?? '—'}
          hint={hasBaseline ? `baseline bundle ${a.baseline_value}` : ''}
        />
      </Box>

      <Box sx={{ display: 'grid', gap: '14px', alignItems: 'stretch', gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 1.5fr) minmax(0, 1fr)' } }}>
        <Panel variant="card" title="Students" sx={{ pb: '6px' }}>
          <StudentsTable students={students.items} metricLabel={a.metric.label} />
          <Typography sx={{ fontSize: 11, color: 'text.secondary', py: '6px' }}>
            {`Showing ${students.items.length} of ${students.total} · sorted by status`}
          </Typography>
        </Panel>
        <Panel
          variant="card"
          title={`Final ${a.metric.label.toLowerCase()}, submitted runs`}
          actions={<Typography sx={{ fontSize: 11, color: 'text.secondary' }}>{a.metric.direction === 'min' ? 'lower is better' : 'higher is better'}</Typography>}
        >
          {results.length === 0 ? (
            <Typography variant="body2" sx={{
              color: "text.secondary"
            }}>No submitted runs yet.</Typography>
          ) : (
            <HorizontalBars
              look="design"
              ariaLabel={`Final ${a.metric.label} of submitted runs`}
              min={lo} max={hi}
              baseline={hasBaseline ? { value: a.baseline_value, label: `baseline ${a.baseline_value}` } : null}
              items={results.map((r) => ({ key: r.execution_id, label: r.name, value: r.value, display: r.value.toFixed(2), tip: `${r.name}: ${r.value.toFixed(2)}` }))}
            />
          )}
        </Panel>
      </Box>
    </Box>
  );
}
