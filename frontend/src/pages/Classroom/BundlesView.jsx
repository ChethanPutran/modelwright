// Bundles published to the course; students download them.
import { Alert, Button, LinearProgress, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import { Panel } from '../../components/ui';
import { useApiData } from '../../hooks/useApiData';
import { formatTime } from '../../utils/format';
import { getCourseBundles } from './api';
import ActionButton from '../../components/ui/ActionButton.jsx';
import { FileDownloadOutlined } from '@mui/icons-material';
import { LIST_PANEL_BODY_SX } from '../../components/ui/tableStyles';

export default function BundlesView({ onDownload }) {
  const { data, error, loading } = useApiData(getCourseBundles);
  if (loading) return <LinearProgress />;
  if (error) return <Alert severity="error">Could not load the course bundles: {error}</Alert>;
  return (
    <Panel title="Published bundles" bodySx={LIST_PANEL_BODY_SX}>
      {data.length === 0 ? <Typography
        variant="body2"
        sx={{
          color: "text.secondary",
          px: 2,
          pb: 1
        }}>Nothing published yet.</Typography> : (
        <Table size="small" aria-label="Published bundles">
          <TableHead><TableRow><TableCell>Title</TableCell><TableCell>File</TableCell><TableCell>Published</TableCell><TableCell /></TableRow></TableHead>
          <TableBody>
            {data.map((b) => (
              <TableRow key={b.id} hover>
                <TableCell>{b.title}</TableCell>
                <TableCell sx={{ fontFamily: 'monospace', fontSize: 12 }}>{b.file_name}</TableCell>
                <TableCell sx={{ color: 'text.secondary' }}>{formatTime(b.published_at)}</TableCell>
                <TableCell align="right"><ActionButton icon={FileDownloadOutlined} label="Download" onClick={() => onDownload(b)}/></TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Panel>
  );
}
