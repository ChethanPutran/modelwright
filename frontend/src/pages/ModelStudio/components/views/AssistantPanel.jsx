// Assistant (d21 "Assistant"): a chat bound to this model graph that explains problems and proposes changes. Proposals
// carry pipeline steps (stage configs), so from Model Studio they are shown and can be discarded, but applying them
// belongs to the Pipeline Canvas. The chat itself is components/assistant/AssistantConversation.
import ViewFrame from '../../../../components/ui/ViewFrame';
import AssistantConversation from '../../../../components/assistant/AssistantConversation.jsx';

export default function AssistantPanel({ onClose, pkg, graphId, selection }) {
  return (
    <ViewFrame panel width={400} onClose={onClose} title="Assistant" subtitle={`Proposals only, you approve · ${pkg.name}`}>
      <AssistantConversation
        key={graphId || 'new'}
        context={{ kind: 'model_graph', pipeline: null, graph_id: graphId || null, dataset_ids: null }}
        focusStep={selection || null}
        hint={`Ask about this graph: why a node is red, how to make it smaller, or describe a goal.${selection ? ` Questions are about the selected node "${selection}".` : ''}`}
      />
    </ViewFrame>
  );
}
