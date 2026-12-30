// Run from the project root with node --test tools/moe.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import '../src/figures/moe.js'

const { route, sample } = globalThis.QKVMoe
const logits = [[2, 1, 1, 0], [0, 1, 3, 2], [1, 3, 0, 1]]
const near = (actual, expected, label) => {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) < 1e-12,
    label + ' got ' + actual + ', expected ' + expected)
}
const sum = xs => xs.reduce((a, b) => a + b, 0)

// Independent reference for the slider range. Normalize all four entries
// first, scan for each next winner left to right, then divide by retained mass.
function reference(scores, k) {
  const exps = scores.map(Math.exp)
  const total = sum(exps)
  const probs = exps.map(x => x / total)
  const ids = []
  while (ids.length < k) {
    let winner = -1
    for (let i = 0; i < 4; ++i) {
      if (!ids.includes(i) && (winner < 0 || probs[i] > probs[winner])) winner = i
    }
    ids.push(winner)
  }
  const mass = sum(ids.map(i => probs[i]))
  return { ids, weights: probs.map((p, i) => ids.includes(i) ? p / mass : 0) }
}

function checkRoute(actual, expected, label) {
  assert.deepEqual(actual.ids, expected.ids, label)
  assert.equal(actual.weights.length, 4, label)
  near(sum(actual.weights), 1, label)
  for (let i = 0; i < 4; ++i) {
    if (expected.ids.includes(i)) near(actual.weights[i], expected.weights[i], label)
    else assert.equal(actual.weights[i], 0, label)
  }
}

test('T20.2 keeps E1 on the tie, then selects E2 when its score rises', () => {
  const base = sample(0, 2)
  assert.deepEqual(base.ids, [0, 1])
  assert.deepEqual(base.values, [1, 4, null, null])
  near(base.shared, 0.5, 'shared')
  near(base.weights[0], 0.7310585786300049, 'E0')
  near(base.weights[1], 0.2689414213699951, 'E1')
  near(base.output, 0.5 + (Math.E + 4) / (Math.E + 1), 'initial output')
  const changed = sample(0, 2, 1.1)
  assert.deepEqual(changed.ids, [0, 2])
  assert.deepEqual(changed.values, [1, null, -1, null])
  near(changed.output, 0.5 + Math.tanh(0.45), 'output after cutoff')
})

test('all 732 slider states and 12 presets match dense softmax and renormalization', () => {
  const settings = [undefined, ...Array.from({ length: 61 }, (_, i) => (i - 20) / 10)]
  for (const [token, initial] of logits.entries()) {
    const all = sample(token, 4)
    assert.equal(all.values.length, 4)
    assert.ok(all.values.every(Number.isFinite))
    for (let k = 1; k <= 4; ++k) {
      for (const override of settings) {
        const preset = override === undefined
        const scores = preset ? initial.slice() : initial.with(2, override)
        const label = 'token ' + token + ', k=' + k + ', scores=[' + scores + ']'
        const expected = reference(scores, k)
        checkRoute(route(scores.slice(), k), expected, label)
        const s = preset ? sample(token, k) : sample(token, k, override)
        assert.deepEqual(s.scores, scores, label)
        checkRoute(s, expected, label)
        assert.equal(s.used, 16 + 48 * (1 + k), label)
        assert.equal(s.values.length, 4, label)
        for (let i = 0; i < 4; ++i) {
          if (expected.ids.includes(i)) near(s.values[i], all.values[i], label)
          else assert.equal(s.values[i], null, label)
        }
        near(s.shared, all.shared, label)
        const mixed = sum(all.values.map((v, i) => v * expected.weights[i]))
        near(s.output, all.shared + mixed, label)
      }
    }
  }
})

test('equal scores use lower IDs first and large offsets preserve the weights', () => {
  for (let k = 1; k <= 4; ++k) {
    checkRoute(route([7, 7, 7, 7], k), reference([0, 0, 0, 0], k), 'all tied')
    for (const offset of [-1000, 1000]) {
      checkRoute(route(logits[0].map(x => x + offset), k), reference(logits[0], k), 'offset ' + offset)
    }
  }
  checkRoute(route([0, -1, 1000, 999], 2), reference([0, -1, 3, 2], 2), 'large scores')
})

test('reject malformed score vectors and invalid expert counts', () => {
  for (const k of [0, -1, 1.5, 5, NaN, Infinity, '2']) {
    assert.throws(() => route(logits[0].slice(), k))
    assert.throws(() => sample(0, k))
  }
  for (const scores of [[], [1, 2, 3], [0, 1, 2, 3, 4], [NaN, 1, 0, 1],
    [0, Infinity, 0, 1], [0, 1, -Infinity, 0], [1, 2, 3, '4']]) {
    assert.throws(() => route(scores, 2))
  }
})
