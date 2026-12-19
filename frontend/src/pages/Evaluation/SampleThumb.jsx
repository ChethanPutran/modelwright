// The thumbnail of an evaluated image, loaded through the API client (so auth headers apply); a neutral box when
// there is no image or it cannot be loaded. An inline data: URL (the contract preview's examples) is shown as is.
import { Box } from '@mui/material';
import useApiImage from '../../hooks/useApiImage';

export default function SampleThumb({ url, alt, size = 92 }) {
  const loaded = useApiImage(url && !url.startsWith('data:') ? url : null, { size: 128 });
  const shown = url?.startsWith('data:') ? url : loaded;
  return shown
    ? <Box component="img" src={shown} alt={alt} sx={{ width: size, height: Math.round(size * 0.76), objectFit: 'cover', borderRadius: '6px' }} />
    : <Box role="img" aria-label={alt} sx={{ width: size, height: Math.round(size * 0.76), borderRadius: '6px', bgcolor: 'action.hover' }} />;
}
