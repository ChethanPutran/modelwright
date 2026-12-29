import { Grid, Card, CardContent, Link, Typography, Box, Paper } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import { HistoryItem } from './HistoryItem';
import { StatusDot } from '../../../components/ui';
import { formatTime } from '../../../utils/format';

export const HistoryTab = ({
  pipelineHistory, onLoad, onDelete, onViewDetails,
  jobHistory, onViewJobDetails,
}) => (
  <Grid container spacing={3}>
    <Grid
      size={{
        xs: 12,
        md: 8
      }}>
      <Card>
        <CardContent>
          <Typography variant="h6" gutterBottom>Canvas history in this browser</Typography>
          <Typography
            variant="body2"
            sx={{
              color: "text.secondary",
              mb: 1
            }}>
            Pipelines saved in the project are under <Link component={RouterLink} to="/pipelines">Pipelines</Link>.
          </Typography>
          {pipelineHistory.length === 0 ? (
            <Typography
              sx={{
                color: "text.secondary",
                textAlign: "center",
                py: 4
              }}>
              Nothing kept in this browser yet.
            </Typography>
          ) : (
            pipelineHistory.map((item) => (
              <HistoryItem
                key={item.id}
                item={item}
                onLoad={onLoad}
                onDelete={onDelete}
                onViewDetails={onViewDetails}
              />
            ))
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
          <Typography variant="h6" gutterBottom>Recent Jobs</Typography>
          {jobHistory.length === 0 ? (
            <Typography
              sx={{
                color: "text.secondary",
                textAlign: "center",
                py: 2
              }}>No recent jobs</Typography>
          ) : (
            <Box sx={{ maxHeight: 400, overflow: 'auto' }}>
              {jobHistory.slice(0, 30).map((job, idx) => (
                <Paper
                  key={job.id || idx}
                  sx={{ p: 1, mb: 1, cursor: 'pointer' }}
                  onClick={() => onViewJobDetails(job)}
                >
                  <Box sx={{ display: 'flex', justifyContent: 'space-between', gap: 1 }}>
                    <Typography variant="body2" noWrap>{job.name || job.job_id}</Typography>
                    <StatusDot status={job.status} size="small" />
                  </Box>
                  <Typography
                    variant="caption"
                    sx={{
                      color: "text.secondary",
                      display: "block"
                    }}>
                    {formatTime(job.created_at)}
                    {job.summary?.count !== undefined ? ` · ${job.summary.count} documents` : ''}
                  </Typography>
                  {job.error && (
                    <Typography variant="caption" color="error" noWrap sx={{
                      display: "block"
                    }}>{job.error}</Typography>
                  )}
                </Paper>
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
          <Typography variant="h6" gutterBottom>Pipeline Tips</Typography>
          {[
            'Save your pipelines to reuse them later',
            'Export pipelines to share with team members',
            'Import JSON files to load existing pipelines',
            'Click on any saved pipeline to load it',
          ].map((t) => (
            <Typography
              key={t}
              variant="body2"
              sx={{
                color: "text.secondary",
                marginBottom: "16px"
              }}>• {t}</Typography>
          ))}
        </CardContent>
      </Card>
    </Grid>
  </Grid>
);