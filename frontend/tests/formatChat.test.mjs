import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeChatAnswer } from '../src/utils/formatChat.js';

test('normalizes plain strings and markdown text cleanly', () => {
  assert.equal(
    normalizeChatAnswer('  **152 passengers survived** out of 418.  '),
    '**152 passengers survived** out of 418.'
  );
});

test('extracts text from Gemini content block arrays and ignores thinking blocks', () => {
  const blocks = [
    { type: 'thinking', thinking: 'secret thought' },
    { type: 'text', text: '**152 passengers survived** out of 418 total passengers.' },
  ];
  assert.equal(
    normalizeChatAnswer(blocks),
    '**152 passengers survived** out of 418 total passengers.'
  );
});

test('extracts text from stringified JSON content-block lists and nested dicts', () => {
  const stringified = JSON.stringify([
    { type: 'text', text: 'The survival rate was **36.36%**.' },
  ]);
  assert.equal(normalizeChatAnswer(stringified), 'The survival rate was **36.36%**.');
  assert.equal(normalizeChatAnswer({ answer: 'Average age is 30.27.' }), 'Average age is 30.27.');
  assert.equal(normalizeChatAnswer(null), '');
});
