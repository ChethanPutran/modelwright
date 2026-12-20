// Backend node type -> builder stage type
export const NODE_TO_STAGE = {
  data_ingestion: 'data_collection',
  data_processing: 'preprocessing',
  tokenization: 'tokenization',
  model_training: 'training',
  model_finetuning: 'finetuning',
  optimization: 'optimization',
  model_deployment: 'deployment',
  model_evaluation: 'evaluation',
  batch_inference: 'batch_inference',
  model_graph: 'model_graph',
  data_pipeline: 'data_pipeline',
  release: 'release',
};

