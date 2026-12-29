/**
 * The stages the builder offers: all the backend lists. `stageApi` holds, by stage id, the calls of the stages that also
 * run outside a pipeline; any other stage, such as every stage a plugin adds, runs only inside one.
 */
export const offeredStages = (stages, stageApi) => stages.map((s) => ({ produces: [], requires: [], ...s, ...stageApi[s.id] }));
