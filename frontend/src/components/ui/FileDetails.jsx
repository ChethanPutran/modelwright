// What is in a stored folder or file: size, the first records of a text file, and the file list. The backend's
// `describe` (core/pipeline/engine/artifact_files.py) gives the same shape for run artifacts and uploaded datasets.
import { Alert, Box, Table, TableBody, TableCell, TableRow, Typography } from '@mui/material';
import { formatBytes } from '../../utils/format';

export default function FileDetails({ details }) {
  return (
    <>
      {details && !details.exists && <Alert severity="warning">The files are no longer on disk.</Alert>}
      {details?.exists && (
        <>
          <Typography variant="subtitle2">
            {details.is_dir ? `${details.file_count.toLocaleString()} ${details.file_count === 1 ? 'file' : 'files'}, ` : ''}{formatBytes(details.size_bytes)}
          </Typography>
          {details.preview && (
            <Box sx={{ mt: 2 }}>
              <Typography variant="subtitle2">First records of {details.preview.file}</Typography>
              {details.preview.columns?.length > 0 && (
                <Typography
                  variant="caption"
                  component="div"
                  sx={{
                    color: "text.secondary",
                    mb: 0.5
                  }}>
                  {`${details.preview.columns.length} columns: ${details.preview.columns.map((c) => `${c.name} (${c.type})`).join(', ')}`}
                </Typography>
              )}
              <Box
                component="pre"
                sx={{
                  bgcolor: 'action.hover', p: 1, borderRadius: 1, fontSize: 12, overflowX: 'auto',
                  whiteSpace: 'pre-wrap', wordBreak: 'break-all', maxHeight: 260,
                }}
              >
                {details.preview.lines.join('\n')}
                {details.preview.truncated ? '\n…' : ''}
              </Box>
            </Box>
          )}
          {details.is_dir && details.files.length > 0 && (
            <Box sx={{ mt: 2 }}>
              <Typography variant="subtitle2">Files</Typography>
              <Table size="small">
                <TableBody>
                  {details.files.map((f) => (
                    <TableRow key={f.path}>
                      <TableCell sx={{ wordBreak: 'break-all' }}>{f.path}</TableCell>
                      <TableCell align="right" sx={{ whiteSpace: 'nowrap' }}>{formatBytes(f.size_bytes)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              {details.files_truncated && (
                <Typography variant="caption" sx={{
                  color: "text.secondary"
                }}>Only the first {details.files.length} files are listed.</Typography>
              )}
            </Box>
          )}
        </>
      )}
    </>
  );
}
