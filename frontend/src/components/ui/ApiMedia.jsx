// A sound or video the API serves, loaded through the API client (useApiImage) so the project and auth headers apply.
import { Box } from '@mui/material';
import useApiImage from '../../hooks/useApiImage';

export function ApiAudio({ src, label, sx }) {
  const loaded = useApiImage(src);
  return <Box component="audio" controls src={loaded || undefined} aria-label={label} sx={{ width: '100%', ...sx }} />;
}

export function ApiVideo({ src, label, sx }) {
  const loaded = useApiImage(src);
  return <Box component="video" autoPlay loop muted playsInline src={loaded || undefined} aria-label={label} sx={sx} />;
}
