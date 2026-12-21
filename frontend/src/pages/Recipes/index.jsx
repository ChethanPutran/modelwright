// Training recipes (d21 "TrainingRecipe"): /recipes lists them, /recipes/:recipeId edits one.
import { useParams, useSearchParams } from 'react-router-dom';
import RecipeEditor from './RecipeEditor';
import RecipeList from './RecipeList';

export default function Recipes() {
  const { recipeId } = useParams();
  // A past revision (?revision=, from a run's page) opens read only; a new key drops unsaved edits of another one.
  const [params] = useSearchParams();
  const revision = params.get('revision') || '';
  return recipeId ? <RecipeEditor key={`${recipeId}|${revision}`} recipeId={recipeId} revision={revision} /> : <RecipeList />;
}
