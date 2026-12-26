// The Model Studio views that take the whole window (d21 "Model Studio"), opened from the studio's More… menu. The code
// view, problems and comments are part of the studio itself (Split/Code, the right panel's tabs).
import PackageOverview from './views/PackageOverview.jsx';
import ComponentLibrary from './views/ComponentLibrary.jsx';
import TensorInspector from './views/TensorInspector.jsx';
import GraphDiff from './views/GraphDiff.jsx';
import AssistantPanel from './views/AssistantPanel.jsx';

export const VIEWS = [
  { key: 'package', label: 'Package overview', View: PackageOverview },
  { key: 'components', label: 'Component library', View: ComponentLibrary },
  { key: 'inspect', label: 'Tensor inspector', View: TensorInspector, needsGraph: true },
  { key: 'diff', label: 'Compare revisions or graphs', View: GraphDiff, needsGraph: true },
  { key: 'assistant', label: 'Assistant', View: AssistantPanel },
];
