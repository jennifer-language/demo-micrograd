# demo-micrograd

A tiny **scalar reverse-mode autodiff engine** written in
[Jennifer](https://github.com/jennifer-language/jennifer), in the spirit of Andrej
Karpathy's [micrograd](https://github.com/karpathy/micrograd) - a worked example of
implementing an autodiff engine in Jennifer.

It is written to be **read in order**. Each edition lives in its own directory and
is a complete, runnable project; the interesting part is the diff from the one
before it.

## What this is for

This is **teaching material, not a library.** The split into versions is the
lesson: each edition adds one idea to the one before it, so you can read the diff
and see exactly what that idea cost. Two things are being taught at once -

- **how an autodiff engine is designed**: why a tape in topological order removes
  the need for a sort, why an op enum plus an exhaustive `match` replaces a closure
  per node, why the parameters have to be the leading nodes of the arena, and how
  to tell a real optimization from a plausible one by measuring it;
- **how to implement autodiff in Jennifer specifically**: value semantics and the
  absence of closures are not obstacles to be worked around here - they are what
  produce the design. A struct field cannot hold a `_backward` closure, and a
  copied `Node` cannot be a shared graph node, so the engine becomes an op enum
  plus integer indices into one arena. The rest follows from that engine: layering
  it with `include`, testing it through `*_test.j` overlays, and measuring it with
  `jennifer profile`.

**It is not production-ready code, and it is not trying to be.** It is scalar - one
node per arithmetic operation - so it is orders of magnitude too slow for real
work; even the two-moons demo in v4 takes seconds for a network of 105 parameters.
There is no tensor type, no autodiff over arrays, no GPU, no serialization, no
numerical-stability work, and the API is shaped for reading rather than for use.
Read it to understand how these systems work, then use a real framework.

## Editions

| Edition      | Tag     | What it adds                                                            |
| ------------ | ------- | ----------------------------------------------------------------------- |
| [`v1/`](v1/) | `1.0.0` | the engine, deliberately minimal: an arena / tape, `Leaf Add Sub Mul Tanh`, `backward`, `sgd` |
| [`v2/`](v2/) | `2.0.0` | **more ops**: `pow`, `relu` (`math.max(0, x)`), `exp` / `ln` (both in `math`), and the constant-operand field `pow` needs |
| [`v3/`](v3/) | `3.0.0` | **a neuron and an MLP**: a neuron is `tanh(sum(w_i * x_i) + b)`; a layer is a list of neurons; a 2-layer MLP is the classic micrograd finale. The parameters are the leading leaf nodes; `resetTo(numParams)` rebuilds the graph each step |
| [`v4/`](v4/) | `4.0.0` | **batching and a real dataset**: two-moons classification with mini-batch SGD, a margin loss and L2 |
| [`v5/`](v5/) | `5.0.0` | **making it fast**: profile first, then stop zeroing the whole tape in `backward`, fold `value op constant` into one node, and apply L2 as weight decay instead of building it as graph. 17% faster, byte-identical output - and two predicted wins that measured at zero |
| [`v6/`](v6/) | `6.0.0` | **seeing it**: the tape rendered as a Graphviz graph with the `dot` module, and the loss curve and decision boundary as SVG with `plot`. The topological order stops being a claim in prose |
| [`v7/`](v7/) | `7.0.0` | **concurrency**: data-parallel batches with `spawn`. Every worker gets a private tape, so the data race is impossible by construction - and the deep copy that guarantees it caps the speedup at ~1.4x. The same code on `jennifer-tiny` is 25x *slower* |
| [`v8/`](v8/) | `8.0.0` | **forward-mode AD**: the other half of autodiff, with dual numbers and no tape at all. One pass per *input* rather than per *output*, measured in both directions - and the reason reverse mode needs a tape in the first place |
| `v9/` (planned) | - | **real optimizers and multi-class**: momentum and Adam (per-parameter state alongside the arena), softmax with cross-entropy, and a three-class dataset |

## Run one

Every edition needs Jennifer 0.29.0 or newer.

```sh
cd v1
jennifer run main.j             # the two demos
jennifer test autograd_test.j   # the gradient-check tests
```

```
$ jennifer run main.j
Demo 1 - loss = tanh(x*w + b)   [x=2, w=-3, b=1]
  loss     = -0.999909
  dloss/dx = -0.000545   (check -0.000545)
  ...
Demo 2 - fit y = 2x + 1 with SGD
  epoch 0:   loss=164.000000  w=0.700000  b=0.240000
  ...
  final:      w=2.008823  b=0.974060   (target w=2, b=1)
```

Each edition has its own README explaining what it does and why.

## Read the diffs

The step from one edition to the next is the lesson, so read it as a diff:

```sh
git diff --no-index v1 v2
git diff --no-index v1/autograd.j v2/autograd.j   # just the engine
```

The directories, not the tags: `v1` and `v2` here are paths, and `--no-index`
keeps git from reading them as revisions.

Every edition lands as **two commits**: one that copies the previous edition
verbatim, then one that changes it. That second commit *is* the diff above, so it
can be linked and reviewed on its own.

## Why directories and not branches

Editions are directories on `main` rather than long-lived branches, so that

- every edition is tested by CI on every push, against a pinned Jennifer release.
  A second, weekly job runs them all against the language's `main` as well:
  Jennifer is pre-1.0 and takes breaking changes at milestone boundaries, so an
  old edition can break through no fault of its own. That job is allowed to fail -
  a red one means an edition needs updating, not that a pull request is broken.
  Better a red weekly check than a learner hitting a parse error;
- a change that belongs in *all* editions (a doc convention, a license header) is
  one commit, not one cherry-pick per branch;
- an edition can still be fixed independently forever: edit `v1/`, tag the next
  `1.0.x`, and the others are untouched.

## Versions

Each edition is versioned on its own, and its tags describe only its directory.

| Tag     | Meaning                                                              |
| ------- | -------------------------------------------------------------------- |
| `N.0.0` | edition N as it landed                                               |
| `N.0.x` | a later fix to edition N, or a change made across all editions       |

The major number is the edition number - a chapter marker, not an
API-compatibility claim. A change made across all editions, such as a new
Jennifer floor, is one commit and bumps every edition's patch number, so `1.0.2`
to `8.0.2` all name the same commit. All editions declare the same floor
(`# pragma-jennifer-version`), so the diff between two editions shows only the
idea that separates them. To see what changed in one edition since it landed:

```sh
git diff 1.0.0 1.0.2 -- v1
```

## Repository layout

| Path          | What                                                        |
| ------------- | ----------------------------------------------------------- |
| `v1/` ...     | one self-contained edition per directory                     |
| `.github/`    | CI: installs the pinned Jennifer release, runs every edition in a matrix |

## License

[MIT](LICENSE).
