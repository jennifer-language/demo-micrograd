# demo-micrograd v5 - making it fast

Same output, 17% less time. The interesting part is not the speedup - it is that
**two of the three optimizations v4 predicted turned out not to matter**, and the
one that did was not on the list.

Part of [demo-micrograd](../README.md). Read [v4](../v4/) first.

`classify.j` produces byte-identical output to v4:

```sh
diff <(jennifer run ../v4/classify.j) <(jennifer run classify.j) && echo "identical"
```

That is the bar for every change here. An optimization that changes the answer is
not an optimization.

## Measure first

v4 ended by naming three suspects: the zeroing pass in `backward`, the copy in
`resetTo`, and constant folding. Before touching any of them:

```sh
jennifer profile classify.j
```

Where the 12.2s of a v4 run actually went:

| Cost | Share | What |
| --- | --- | --- |
| `node()` append | 19.5% | 668,505 node constructions |
| reverse walk | 23.3% | the actual backprop |
| `accum()` | 12.9% | 987,049 gradient accumulations |
| **`backward`'s zeroing pass** | **10.7%** | 578,250 writes of `grad = 0.0` |
| `def n as Node init $tape[$i]` | 5.6% | copying each node to read it |
| `resetTo` | 3.2% | 1.5% slice + 1.7% zeroing survivors |

The profile immediately reorders the plan. `resetTo`'s copy is 1.5%, not the win
v4 imagined. And the biggest single lever is not in the list at all: it is the
**number of nodes**, since `node()` and `accum()` together are a third of the run.

## What shipped

Each measured on its own, wall clock, median of three runs:

| Change | Time | Delta |
| --- | --- | --- |
| v4 baseline | 10.75s | - |
| drop `backward`'s zeroing pass | 9.78s | **-9.0%** |
| add `addc` / `mulc` constant folding | 9.57s | **-2.1%** |
| apply L2 as weight decay, not as graph | 8.95s | **-6.5%** |
| **v5 total** | **8.95s** | **-16.7%** |

### 1. `backward` no longer zeroes the tape (-9.0%)

Every call walked all 2313 nodes writing `grad = 0.0`, and nearly every one of
those writes was redundant: `node` already gives a fresh node `grad: 0.0`, and
`resetTo` already zeroes the prefix it keeps. The work was being done twice, once
over ~100 surviving nodes and once over all ~2300.

v5 drops the pass and states the precondition instead:

> **Precondition: every gradient on the tape is 0.**

maintained at the two places that can break it - `node` (born zero) and `resetTo`
(zeroes the survivors). `zeroGrads()` is there for the one case that genuinely
needs it: running `backward` twice over the same graph.

This is a real trade, not a free lunch, so it is pinned by two tests.
`testGradientsStartZero` asserts the invariant holds; `testSecondBackwardNeedsZeroGrads`
asserts what happens when you violate it - gradients accumulate across both passes -
so the behaviour is documented by a failing-if-changed test rather than discovered
by someone whose gradients are quietly twice as large as they should be.

### 2. `addc` / `mulc` (-2.1%)

The constant-operand ops from micrograd: `addc(i, k)` computes exactly what
`add(i, leaf(k))` does, in one node instead of two, and its backward rule reads
`Node.c` rather than fetching a second tape entry.

Worth being honest about the size. It removes 13 nodes out of 2313 per batch -
**0.6% of the tape** - yet buys 2.1% of wall clock, because the saving is not only
the node but the tape read in `backward`. It is a good change, and it makes the
training loop read better (no throwaway leaves for literals), but a 0.6% node
reduction was never going to be the headline. The measurement said so before any
code was written.

### 3. L2 as weight decay (-6.5%)

The change that mattered, and the one v4 did not predict.

v4 built the regularizer as real nodes: 105 `powc` nodes plus 105 `add` nodes,
**210 of every batch's 2313 nodes**, all constructed, walked backward, and thrown
away - to compute a gradient that is known in closed form. `d(alpha * p^2)/dp` is
`2*alpha*p`.

So `sgdStepDecay` adds that term straight into each parameter's gradient and
steps:

```jennifer
accum($ps[$k], 2.0 * $alpha * valueOf($ps[$k]));
sgd($ps[$k], $lr);
```

`testWeightDecayMatchesL2Graph` builds both forms on the same seeded network and
asserts the resulting parameters agree to 1e-12. **The cheapest node is the one you
never create.**

## What did not work

Two changes were implemented, measured, and reverted or kept for other reasons.
Both are more instructive than the wins.

**Reading node fields directly instead of copying the struct: 0%.** The profiler
was clear that `def n as Node init $tape[$i]` cost 5.6% - it copies a six-field
struct for every node visited. Replacing every `$n.field` with `$tape[$i].field`
measured 9.72s against 9.78s: no change, inside the noise. The copy's cost simply
moved into repeated index lookups. Reverted, because `$n.grad` reads better than
`$tape[$i].grad`.

**Replacing `lists.slice` with a native slice in `resetTo`: 0%.** `$tape[..$keep]`
measured identically to `lists.slice($tape, 0, $keep)`. It was kept anyway, because
it lets `autograd.j` drop `use lists;` entirely - a dependency win, not a speed one,
and the README should not claim otherwise. The deeper fix (a logical tape length,
so the prefix is never copied at all) would touch every `len($tape)` in the engine
for the 1.5% the profile measured. Not worth it.

The editions before this one use the native slice too now: Jennifer 0.27
deprecates `lists.slice`, and v1 to v4 were updated for it, so this change no longer
shows in the v4-to-v5 diff. The measurement above is from when it still did.

## What is left

`node()` is still 21% of the run and `accum()` 15%. Those are 612,005 node
constructions and 928,299 accumulations - the irreducible cost of building a graph
one scalar at a time in a tree-walking interpreter. Making *those* faster is not an
optimization any more; it is a different design, which is where a tensor engine
would come in: one node per *array* operation instead of one per scalar.

## Files

| File              | What                                                                  |
| ----------------- | --------------------------------------------------------------------- |
| `autograd.j`      | the engine - **changed for the first time since v2**: `AddC` / `MulC`, no zeroing pass, `zeroGrads` |
| `nn.j`            | network layer, plus `sgdStepDecay`                                    |
| `moons.j`         | the dataset - unchanged from v4                                       |
| `main.j`, `mlp.j` | the earlier demos - unchanged, still correct on the new engine         |
| `classify.j`      | two moons, now with folded constants and weight decay                 |
| `autograd_test.j` | engine tests (17)                                                     |
| `nn_test.j`       | network tests (15)                                                    |
| `moons_test.j`    | dataset tests (7)                                                     |

## Run it

```sh
jennifer run classify.j          # ~9s, same output as v4's ~10.7s
jennifer profile classify.j      # see for yourself where it goes now

jennifer test autograd_test.j
jennifer test nn_test.j
jennifer test moons_test.j
```
