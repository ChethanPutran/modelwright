import { Grid, Card, CardContent, Typography, List, ListItem, ListItemIcon, ListItemText, Divider, Box } from '@mui/material';
import {
  PlayArrow as PlayArrowIcon, CheckCircle as CheckCircleIcon,
  Error as ErrorIcon,
} from '@mui/icons-material';
import { JobStatusCard } from './JobStatusCard';
import { statusCounts } from '../../../utils/jobCounts';

// A pipeline run is not a job of its own, so runs and background jobs (imports, labeling, collection) are counted apart.
const Counts = ({ title, items }) => {
  const c = statusCounts(items);
  return (
    <>
      <Typography variant="h6" gutterBottom>{title}</Typography>
      <Typography variant="caption" sx={{
        color: "text.secondary"
      }}>{items.length ? `The latest ${items.length}` : 'None yet'}</Typography>
      <List dense>
        <ListItem><ListItemIcon><PlayArrowIcon color="info" /></ListItemIcon><ListItemText primary="Unfinished" secondary={c.running} /></ListItem>
        <ListItem><ListItemIcon><CheckCircleIcon color="success" /></ListItemIcon><ListItemText primary="Completed" secondary={c.completed} /></ListItem>
        <ListItem><ListItemIcon><ErrorIcon color="error" /></ListItemIcon><ListItemText primary="Failed" secondary={c.failed} /></ListItem>
      </List>
    </>
  );
};

export const ActiveJobsTab = ({ activeJobs, runs, jobs, onCancel, onViewDetails, onControl }) => (
  <Grid container spacing={3}>
    <Grid
      size={{
        xs: 12,
        md: 8
      }}>
      <Card>
        <CardContent>
          <Typography variant="h6" gutterBottom>Active Jobs</Typography>
          {activeJobs.length === 0 ? (
            <Typography
              sx={{
                color: "text.secondary",
                textAlign: "center",
                py: 4
              }}>No background job is running. Pipeline runs are on the Runs screen.</Typography>
          ) : (
            <Box>
              {activeJobs.map((job) => (
                <JobStatusCard
                  key={job.id}
                  job={job}
                  onCancel={onCancel}
                  onViewDetails={onViewDetails}
                  onControl={onControl}
                />
              ))}
            </Box>
          )}
        </CardContent>
      </Card>
    </Grid>

    <Grid
      size={{
        xs: 12,
        md: 4
      }}>
      <Card>
        <CardContent>
          <Counts title="Pipeline runs" items={runs} />
          <Divider sx={{ my: 2 }} />
          <Counts title="Background jobs" items={jobs} />
        </CardContent>
      </Card>
    </Grid>
  </Grid>
);
