import { Card, CardContent, Box, Typography, LinearProgress, Alert, Button } from '@mui/material';
import { StatusDot, isJobControllable, isJobPaused, jobDisplayStatus } from '../../../components/ui';
import Can from '../../../components/ui/Can.jsx';

export const JobStatusCard = ({ job, onCancel, onViewDetails, onControl }) => (
  <Card sx={{ mb: 1 }}>
    <CardContent>
      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <Box>
          <Typography variant="subtitle2">{job.name || `${job.type} Job`}</Typography>
          <Typography variant="caption" sx={{
            color: "text.secondary"
          }}>ID: {job.id}</Typography>
        </Box>
        <StatusDot status={jobDisplayStatus(job)} />
      </Box>

      {job.progress !== undefined && (
        <Box sx={{ mt: 1 }}>
          <LinearProgress variant="determinate" value={job.progress} sx={{ height: 4, borderRadius: 2 }} />
          <Typography
            variant="caption"
            sx={{
              color: "text.secondary",
              mt: 0.5,
              display: 'block'
            }}>
            {job.progress}% complete
          </Typography>
        </Box>
      )}

      {job.error && <Alert severity="error" sx={{ mt: 1, py: 0 }}>{job.error}</Alert>}

      <Box sx={{ mt: 1, display: 'flex', gap: 1 }}>
        <Button size="small" onClick={() => onViewDetails(job)}>Details</Button>
        {isJobControllable(job) && onControl && (
          <>
            <Can action="write" what="control a job"><Button size="small" onClick={() => onControl(job.id, isJobPaused(job) ? 'resume' : 'pause')}>
              {isJobPaused(job) ? 'Resume' : 'Pause'}
            </Button></Can>
            <Can action="write" what="stop a job"><Button size="small" color="error" onClick={() => onControl(job.id, 'stop')}>Stop</Button></Can>
          </>
        )}
        {job.status === 'running' && !onControl && (
          <Button size="small" color="error" onClick={() => onCancel(job.id)}>Cancel</Button>
        )}
      </Box>
    </CardContent>
  </Card>
);