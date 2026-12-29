// Run keeps the canvas as a saved pipeline of the project (ISS-0659).
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { canvasName, copiedFrom, linkOf, runSaved, saveCanvas, unsavedSteps } = await import('../src/pages/Dashboard/components/builder/savedCanvas.js');

const step = (id, name, config = {}) => ({ id, type: id, name, config });
const doc = (stages) => ({ nodes: stages.map((s) => ({ id: s.id, type: s.type, name: s.name, settings: s.config })), edges: [] });
const tagged = (stages, link) => stages.map((s) => ({ ...s, savedAs: link.id }));

// A server that moves a Training step's settings into a new recipe, as POST and PUT /pipelines/definitions do.
function server() {
  const saved = new Map();
  let recipes = 0;
  const fail = (httpStatus) => { throw Object.assign(new Error('refused'), { httpStatus }); };
  const store = (document) => ({
    ...document,
    nodes: document.nodes.map((n) => (n.type === 'training' && !n.settings.recipe ? { ...n, settings: { recipe: `r${++recipes}` } } : n)),
  });
  const put = (d) => { saved.set(d.id, d); return d; };
  return {
    saved,
    recipes: () => recipes,
    createDefinition: async (name, document) => put({ id: `p${saved.size + 1}`, name, revision: 1, document: store(document) }),
    getDefinition: async (id) => saved.get(id) ?? fail(404),
    saveDefinition: async ({ id, name, document, revision }) => {
      if (!saved.has(id)) fail(404);
      if (saved.get(id).revision !== revision) fail(409);
      return put({ id, name, revision: revision + 1, document: store(document) });
    },
  };
}
const save = (api, stages, link, name) => saveCanvas({ stages, document: doc(stages), link, name, api });

test('the first run saves the canvas, and running it again adds nothing', async () => {
  const api = server();
  const stages = [step('training', 'Training', { lr: 1 }), step('evaluation', 'Evaluation')];
  const link = await save(api, stages, null);
  assert.equal(api.saved.get(link.id).name, 'Training → Evaluation');
  assert.equal(await save(api, tagged(stages, link), link), link);
  assert.equal(api.saved.size, 1);
  assert.equal(api.saved.get(link.id).revision, 1);
});

test('a changed canvas updates its pipeline, and an unchanged Training step keeps its recipe', async () => {
  const api = server();
  const stages = [step('training', 'Training', { lr: 1 })];
  const first = await save(api, stages, null);
  const more = [...tagged(stages, first), step('evaluation', 'Evaluation')];
  const second = await save(api, more, first);
  assert.equal(second.id, first.id);
  assert.equal(second.revision, 2);
  assert.equal(api.saved.get(first.id).document.nodes.length, 2);
  assert.equal(api.recipes(), 1);
  const changed = tagged(more, second).map((s) => (s.id === 'training' ? { ...s, config: { lr: 2 } } : s));
  await save(api, changed, second);
  assert.equal(api.recipes(), 2);
});

test('a pipeline deleted or edited elsewhere is not overwritten: the canvas is saved as a new one', async () => {
  const api = server();
  const stages = [step('training', 'Training')];
  const link = await save(api, stages, null);
  api.saved.get(link.id).revision = 5;
  // The pipeline edited elsewhere: a changed canvas is refused with 409.
  const second = await save(api, tagged([...stages, step('evaluation', 'Evaluation')], link), link);
  assert.notEqual(second.id, link.id);
  assert.equal(api.saved.get(link.id).document.nodes.length, 1);
  api.saved.delete(second.id);
  const third = await save(api, tagged(stages, second), second);
  assert.ok(api.saved.has(third.id));
});

test('naming a pipeline that Run made renames it; naming one the user saved makes another', async () => {
  const api = server();
  const stages = [step('training', 'Training')];
  const run = await save(api, stages, null);
  const named = await save(api, tagged(stages, run), run, 'Ship log');
  assert.equal(named.id, run.id);
  assert.equal(api.saved.get(run.id).name, 'Ship log');
  const other = await save(api, tagged(stages, named), named, 'Second');
  assert.notEqual(other.id, named.id);
});

test('other failures are passed on', async () => {
  const api = { ...server(), createDefinition: async () => { throw Object.assign(new Error('no'), { httpStatus: 403 }); } };
  await assert.rejects(save(api, [step('training', 'Training')], null), /no/);
});

test('a new canvas is not linked to the pipeline of the last one', () => {
  const link = { id: 'p1' };
  assert.equal(linkOf([step('training', 'Training')], link), null);
  assert.equal(linkOf([{ ...step('training', 'Training'), savedAs: 'p1' }], link), link);
});

test('a copy of a saved pipeline runs as that pipeline; an added step makes it a new one', () => {
  const copy = { ...step('training', 'Training'), definitionId: 'p9' };
  assert.equal(copiedFrom([copy]), 'p9');
  assert.equal(copiedFrom([copy, step('evaluation', 'Evaluation')]), null);
  assert.equal(copiedFrom([]), null);
});

test('steps in no saved pipeline are counted, and long pipelines get a short name', () => {
  assert.equal(unsavedSteps([]), 0);
  assert.equal(unsavedSteps([{ ...step('a', 'A'), savedAs: 'p1' }]), 0);
  assert.equal(unsavedSteps([{ ...step('a', 'A'), savedAs: 'p1' }, step('b', 'B')]), 2);
  assert.equal(canvasName(['A', 'B', 'C', 'D', 'E'].map((n) => step(n, n))), 'A → B → C + 2 more');
});

test('Run on a saved pipeline starts it directly, after saving its edits (ISS-0616)', async () => {
  const started = [];
  const run = async (d) => { started.push(d); return { ok: true }; };
  const open = { id: 'p1', revision: 1 };
  assert.deepEqual(await runSaved({ definition: open, dirty: false, save: () => assert.fail('nothing to save'), run }), { ok: true });
  await runSaved({ definition: open, dirty: true, save: async () => ({ id: 'p1', revision: 2 }), run });
  assert.deepEqual(started.map((d) => d.revision), [1, 2]);
  // Edits that could not be saved are not run without them.
  assert.equal(await runSaved({ definition: open, dirty: true, save: async () => null, run }), null);
  assert.equal(started.length, 2);
});
