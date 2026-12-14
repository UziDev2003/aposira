import test from 'node:test';
import assert from 'node:assert/strict';
import {cameraIds, addToWall} from '../src/cameraWall.ts';
test('batch camera IDs stay stable when repeating a calibrated upload', () => {
  assert.deepEqual(cameraIds(' aisle ', 3), ['aisle', 'aisle-2', 'aisle-3']);
  assert.throws(() => cameraIds('a'.repeat(128), 2));
  assert.throws(() => cameraIds(' ', 1));
  assert.throws(() => cameraIds('test', 5));
});
test('wall preserves running feeds and never silently replaces one at capacity', () => {
  assert.deepEqual(addToWall(['a', 'b'], ['b', 'c']), ['b','c','a']);
  assert.throws(() => addToWall(['a','b','c'], ['d','e']));
});
