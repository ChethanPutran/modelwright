// The recipe that configured the chosen run (RunDetail.recipe_binding), under the run's heading: its name, the
// revision the run used and how the step asked for it, whether a newer revision exists, a link to that revision and a
// button that runs the pipeline again with the same revision (POST /pipelines/executions/{id}/rerun).
import { Box, Button, Link } from '@mui/material';
import { Link as RouterLink } from 'react-router-dom';
import Can from '../../../components/ui/Can.jsx';
import useApiData from '../../../hooks/useApiData';
import { getRecipe } from '../../Recipes/api';
import { recipeFacts, recipeLink, recipeText } from './runRecipe';

export default function RunRecipe({ binding, canRerun, busy, onRerun }) {
  const recipe = useApiData(() => binding?.id && getRecipe(binding.id), `recipe|${binding?.id}`);
  const facts = recipeFacts(binding, recipe.data, Boolean(recipe.error));
  if (!facts) return null;
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '10px', fontSize: 13, color: 'text.secondary' }}
         data-testid="run-recipe">
      <span>{recipeText(facts)}</span>
      {!facts.missing && (
        <Link component={RouterLink} to={recipeLink(binding)} sx={{ fontSize: 13 }}>{`Open revision ${facts.used}`}</Link>
      )}
      {canRerun && (
        <Can action="write" what="run a pipeline">
          <Button size="small" variant="outlined" disabled={busy} onClick={onRerun}>
            {`Run again with revision ${facts.used}`}
          </Button>
        </Can>
      )}
    </Box>
  );
}
