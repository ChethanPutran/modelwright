// An <img> of an API-served image (useApiImage: loaded with the project and auth headers). Hidden until it has
// loaded, and stays hidden when it cannot be loaded. `params` are query parameters of the request (e.g. { thumb: 160 }).
import { Box } from '@mui/material';
import useApiImage from '../../hooks/useApiImage';

export default function ApiImage({ src, alt = '', sx, params }) {
  const loaded = useApiImage(src, params);
  return <Box component="img" src={loaded || undefined} alt={alt} sx={{ ...sx, visibility: loaded ? 'visible' : 'hidden' }} />;
}
