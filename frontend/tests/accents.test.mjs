// Contrast of the accent and the people colours (WCAG 2.1 AA: 4.5:1 for text). ISS-0674.
import assert from 'node:assert/strict';
import { test } from 'node:test';

const { PEOPLE, accents, contrast, textOn } = await import('../src/components/accents.js');

test('white text is readable on filled accent surfaces, hovered too', () => {
  for (const { fill, fillHover } of Object.values(accents)) {
    assert.ok(contrast('#FFFFFF', fill) >= 4.5);
    assert.ok(contrast('#FFFFFF', fillHover) >= 4.5);
  }
});

test('the accent is readable as a link on the page and on a card', () => {
  for (const paper of ['#FFFFFF', '#F5F5F7']) assert.ok(contrast(accents.light.main, paper) >= 4.5);
  for (const paper of ['#1E1E1E', '#161617']) assert.ok(contrast(accents.dark.main, paper) >= 4.5);
});

test('white initials are readable on every avatar and cursor colour', () => {
  for (const [name, colour] of Object.entries(PEOPLE)) assert.ok(contrast('#FFFFFF', colour) >= 4.5, name);
});

test('text on a brand colour is white or dark, whichever reads', () => {
  assert.ok(Math.abs(contrast('#FFFFFF', '#000000') - 21) < 0.01);
  for (const brand of ['#FFB000', '#20A0E0', '#0B5CC8', '#8E44AD', '#E07A00']) assert.ok(contrast(textOn(brand), brand) >= 4.5, brand);
  assert.equal(textOn('orange'), '#FFFFFF');
});
