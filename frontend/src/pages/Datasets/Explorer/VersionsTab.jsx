// Version history: every version with where it came from, and the diff of the selected one against its parent.
import { Box, Table, TableBody, TableCell, TableHead, TableRow, Typography } from '@mui/material';
import RowName from '../../../components/ui/RowName';
import { Panel } from '../../../components/ui';
import { formatTime } from '../../../utils/format';
import { DiffSummary } from './VersionStrip';
import { LIST_PANEL_BODY_SX } from '../../../components/ui/tableStyles';

export default function VersionsTab({ versions, selected, onSelect, diff, unit }) {
  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      <Panel title="Versions" bodySx={LIST_PANEL_BODY_SX}>
        <Table size="small" aria-label="Versions">
          <TableHead>
            <TableRow>
              <TableCell>Version</TableCell>
              <TableCell>Created</TableCell>
              <TableCell align="right">{unit}</TableCell>
              <TableCell>Note</TableCell>
              <TableCell>Built by</TableCell>
              <TableCell>Content hash</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {versions.map((v) => (
              <TableRow key={v.version} hover selected={v.version === selected} onClick={() => onSelect(v.version)} sx={{ cursor: 'pointer' }}>
                <TableCell sx={{ fontWeight: v.is_current ? 600 : 400 }}><RowName aria-pressed={v.version === selected} onClick={() => onSelect(v.version)}>{v.version}</RowName>{v.is_current ? ' (current)' : ''}</TableCell>
                <TableCell>{formatTime(v.created_at)}</TableCell>
                <TableCell align="right">{v.item_count.toLocaleString()}</TableCell>
                <TableCell>{v.note}</TableCell>
                <TableCell>{v.produced_by ? `${v.produced_by.pipeline_name}${v.produced_by.revision ? ` rev ${v.produced_by.revision}` : ''}` : 'upload'}</TableCell>
                <TableCell sx={{ fontFamily: 'ui-monospace, Menlo, monospace', fontSize: 12 }}>{v.sha256}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Panel>
      <Panel title={diff ? `Changes in ${diff.to_version}` : 'Changes'}>
        {diff ? <DiffSummary diff={diff} unit={unit === 'episodes' ? unit : 'rows'} /> : <Typography variant="body2" sx={{
          color: "text.secondary"
        }}>The first version has nothing to compare with.</Typography>}
      </Panel>
    </Box>
  );
}
