import assert from 'node:assert/strict';
import { test } from 'node:test';
import { joinPairs, parsePairs, splitList } from '../src/pages/DataPipelines/columnValues.js';

test('column lists and rename pairs round-trip through their text form', () => {
  assert.deepEqual(splitList('a, b,,c '), ['a', 'b', 'c']);
  assert.deepEqual(parsePairs('Age:age, Sex:sex'), [{ old: 'Age', new: 'age' }, { old: 'Sex', new: 'sex' }]);
  assert.equal(joinPairs(parsePairs('Age:age, Sex:sex')), 'Age:age, Sex:sex');
  assert.deepEqual(parsePairs(''), []);
});
