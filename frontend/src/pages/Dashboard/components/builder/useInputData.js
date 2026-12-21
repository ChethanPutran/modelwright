// The data a step reads, shared by the inspector and the add-step form: the project's uploaded datasets (choices for a
// data input) and the columns of the data a step reads, so column settings (target, time) offer them as choices.
import { useMemo } from 'react';
import useApiData from '../../../../hooks/useApiData';
import { apiService } from '../../../../services/api';
import { dataSourceOf } from '../../../../utils/dataInput';

/** The uploaded datasets a step can read (not plain files or folders). */
export function useUploadedDatasets() {
  const uploaded = useApiData(() => apiService.listDatasets(), 'stage-form-datasets');
  return useMemo(
    () => (Array.isArray(uploaded.data) ? uploaded.data.filter((d) => d.kind !== 'folder' && d.kind !== 'file') : []),
    [uploaded.data],
  );
}

/** `{ columns, message }` of the data `config` reads: the columns a Data pipeline step writes
 * (GET /data-pipelines/{id}/output-columns) or an uploaded dataset's (GET /datasets/{id}/columns). `wiring` follows
 * empty data inputs along the arrows (`{ sourceOf, stepId }`, see dataSourceOf). */
export function useInputColumns(stages, config, datasets, wiring = {}) {
  const source = dataSourceOf(stages, config, wiring);
  const dataset = source?.path ? datasets.find((d) => d.path === source.path) : null;
  const url = source?.pipelineId
    ? `/data-pipelines/${encodeURIComponent(source.pipelineId)}/output-columns`
    : dataset ? `/datasets/${encodeURIComponent(dataset.id)}/columns` : null;
  const loaded = useApiData(() => (url ? apiService.request(url) : null), url ? `stage-columns|${url}` : null);
  return {
    columns: url ? loaded.data?.columns || [] : [],
    message: url ? loaded.data?.message || loaded.error : null,
  };
}
