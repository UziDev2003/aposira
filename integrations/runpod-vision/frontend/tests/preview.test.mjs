import test from 'node:test';
import assert from 'node:assert/strict';
import { PreviewBuffer } from '../src/previewBuffer.ts';

test('a burst cannot queue a long playback delay or replay after close', t => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const images = [];
  const buffer = new PreviewBuffer(blob => images.push(blob.size));
  for (let i = 1; i <= 20; i++) buffer.push(new Blob(['x'.repeat(i)]));
  t.mock.timers.tick(65);
  assert.equal(images[0], 17);
  buffer.close();
  t.mock.timers.tick(500);
  assert.deepEqual(images, [17, 20]);
});
