# demo-micrograd v2 - more ops

v1 with four more operations: `powc`, `logOp`, `expOp`, `reluOp`. The engine's
shape does not change - this edition is about what it costs to add an operation to
a tape design, which is exactly one forward function and one `match` arm.

Part of [demo-micrograd](../README.md). Read [v1](../v1/) first; the diff is the
lesson:

```sh
git diff --no-index ../v1/autograd.j autograd.j
```

## What changed

**Four ops, four backward rules.**

| Forward             | Value          | Backward rule                        |
| ------------------- | -------------- | ------------------------------------ |
| `powc(i, k)`        | `i ** k`       | `k * x^(k-1) * grad`                 |
| `logOp(i)`          | `ln(i)`        | `(1/x) * grad`                       |
| `expOp(i)`          | `exp(i)`       | `n.data * grad` (reuses the forward value) |
| `reluOp(i)`         | `max(0, i)`    | `grad` where `x > 0`, nothing elsewhere |

**One new field.** `Node` gains `c as float`, and `node()` a fifth parameter. Only
`Pow` uses it, to hold the exponent.

That field is the interesting part. `powc` takes a plain `float`, not a node, so
**no gradient flows to the exponent** - the same restriction micrograd puts on
`__pow__`. A node exponent would need

```
d/dy x^y = x^y * ln(x)
```

which is undefined for `x <= 0`, so a general power op would have to either reject
half its inputs or return a non-finite value. Jennifer errors on non-finite float
results rather than producing `NaN`, so the restriction is not optional here; it is
the design.

**`relu` is kinked**, and its derivative at exactly 0 does not exist. The backward
rule passes nothing through there, matching micrograd's `(out.data > 0) * out.grad`.
`testReluAtZero` pins that convention down so a later refactor cannot quietly
change it.

## What did not change

`backward` still walks the tape once in reverse index order, with no sort. Adding
four ops did not touch the traversal at all - only the `match` inside it, which the
exhaustiveness check forces you to extend. Comment out any one of the four new arms
and the file stops compiling; that is the property worth taking away from this
edition.

Demos 1 and 2 produce byte-identical output to v1.

## Files

| File              | What                                                                  |
| ----------------- | --------------------------------------------------------------------- |
| `autograd.j`      | the engine - now nine ops                                             |
| `main.j`          | Demo 1 (gradient check) + Demo 2 (fit a line) + Demo 3 (the new ops)  |
| `autograd_test.j` | a `jennifer test` overlay - 12 tests                                  |

## Run it

```sh
jennifer run main.j             # the three demos
jennifer test autograd_test.j   # the gradient-check tests
```
