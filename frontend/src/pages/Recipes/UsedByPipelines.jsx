// The saved pipelines with a step that names a recipe (GET /recipes/{id}/pipelines), as links to their pipeline page.
// Shown on a recipe and on a sweep of it; renders nothing when no pipeline uses the recipe.
import { Box, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import useApiData from '../../hooks/useApiData';
import { listRecipePipelines } from './api';

export default function UsedByPipelines({ recipeId }) {
  const found = useApiData(() => (recipeId ? listRecipePipelines(recipeId) : null), `recipe-pipelines|${recipeId}`);
  const list = Array.isArray(found.data) ? found.data : [];
  if (!list.length) return null;
  return (
    <Box sx={{ fontSize: 12, color: 'text.secondary', display: 'flex', gap: 1, flexWrap: 'wrap' }}>
      Used by pipeline
      {list.map((p) => (
        <Link key={p.id} component={RouterLink} to={`/pipelines/${encodeURIComponent(p.id)}`} underline="none">{p.name}</Link>
      ))}
    </Box>
  );
}
