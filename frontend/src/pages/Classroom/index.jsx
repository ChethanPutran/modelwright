// Classroom (d21 "Classroom"): instructor view of a course project. Tabs: each assignment, the roster, and the bundles
// published to the course.
import { useState } from 'react';
import { Alert, Box, Button, LinearProgress, TextField } from '@mui/material';
import { useNavigate } from 'react-router-dom';
import { PageHeading, designPageSx } from '../../components/ui';
import SegmentedControl from '../../components/ui/SegmentedControl';
import { apiService } from '../../services/api';
import { useApiData } from '../../hooks/useApiData';
import { errorText, runAction } from '../../utils/plannedAction';
import { bundleDownloadPath, getClassroom, publishBundle, setupClassroom } from './api';
import AssignmentView from './AssignmentView';
import BundlesView from './BundlesView';
import PublishDialog from './PublishDialog';
import RosterView from './RosterView';

export default function Classroom() {
  const navigate = useNavigate();
  const { data: course, error, loading, reload } = useApiData(getClassroom);
  const [setup, setSetup] = useState({ code: '', title: '' });
  const [tab, setTab] = useState(null);
  const [message, setMessage] = useState(null);
  const [publishing, setPublishing] = useState(false);

  const download = async (bundle) => {
    try {
      const blob = await apiService.request(bundleDownloadPath(bundle.export_id), { responseType: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = bundle.file_name;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setMessage({ severity: 'error', text: errorText(err) });
    }
  };

  if (loading) return <LinearProgress />;
  if (error) {
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: '10px', maxWidth: 420, ...designPageSx(16, 20) }}>
        <Alert severity="info">This project is not a course yet ({error}). An instructor can set it up here.</Alert>
        {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}
        <TextField size="small" label="Course code" value={setup.code} onChange={(e) => setSetup({ ...setup, code: e.target.value })} />
        <TextField size="small" label="Course title" value={setup.title} onChange={(e) => setSetup({ ...setup, title: e.target.value })} />
        <Button
          variant="contained" disabled={!setup.code.trim() || !setup.title.trim()}
          onClick={async () => { const done = await runAction(() => setupClassroom({ code: setup.code.trim(), title: setup.title.trim() }), 'Classroom set up.'); if (done.severity === 'success') reload(); else setMessage(done); }}
        >
          Set up classroom
        </Button>
      </Box>
    );
  }

  const tabs = [...course.assignments.map((a) => ({ id: a.id, label: a.title })), { id: 'students', label: 'Students' }, { id: 'bundles', label: 'Bundles' }];
  const current = tab || tabs[0].id;
  const assignment = course.assignments.find((a) => a.id === current);
  const instructor = course.viewer_role === 'instructor';

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: '14px', minWidth: 0, ...designPageSx(16, 20) }}>
      <PageHeading
        title={`${course.code} · ${course.title}`}
        subtitle={`Classroom · ${course.student_count} students · ${course.viewer_role} view`}
        beside={<SegmentedControl variant="pill" ariaLabel="Course view" options={tabs} value={current} onChange={setTab} />}
      >
        {instructor && <Button variant="outlined" onClick={() => setPublishing(true)}>Publish Bundle…</Button>}
        <Button variant="contained" onClick={() => navigate('/dashboard?tab=runs')}>Compare All Runs</Button>
      </PageHeading>

      {message && <Alert severity={message.severity} onClose={() => setMessage(null)}>{message.text}</Alert>}

      {assignment && <AssignmentView assignmentId={assignment.id} onDownload={download} />}
      {current === 'students' && <RosterView />}
      {current === 'bundles' && <BundlesView onDownload={download} />}

      <PublishDialog
        open={publishing} onClose={() => setPublishing(false)}
        onPublish={async (body) => { setPublishing(false); setMessage(await runAction(() => publishBundle(body), `${body.title} published.`)); }}
      />
    </Box>
  );
}
