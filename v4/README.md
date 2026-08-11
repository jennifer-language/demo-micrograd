# demo-micrograd v4 - batching and a real dataset

Four hand-written examples become 100 generated ones, full-batch becomes
mini-batch, and squared error becomes a margin loss with regularization. This is
micrograd's demo notebook: two moons, classified.

Part of [demo-micrograd](../README.md). Read [v3](../v3/) first.

**The engine still has not changed.** `autograd.j` has been byte-identical since
v2:

```sh
diff ../v2/autograd.j autograd.j && echo "identical"
```

Three editions of new capability - an MLP, a real dataset, mini-batch training -
and the tape underneath is the same file it was when it knew nine operations and
nothing else.

## What changed

**`moons.j`** generates the dataset: two interleaving half circles, `-1` and `+1`,
with Gaussian noise from `stats.normalSample`. It is pure data - it touches neither
the tape nor the network, so a program can include it alongside `nn.j` without
splicing the engine twice.

**`nn.j`** gains a per-layer activation:

```jennifer
def enum Act { Tanh, Relu, Linear };
```

`mlpNew` is unchanged in behaviour (tanh everywhere, so v3's `mlp.j` still runs
verbatim); `mlpNewClassifier` builds relu hidden layers and a **linear** output.
The linear output is the load-bearing part: a margin loss needs `y * score` to be
able to exceed 1, and a tanh output cannot reach 1 at all, so the same network
could never drive the margin to zero. `testLinearOutputIsUnbounded` pins that down.

**`classify.j`** is the new program:

- **mini-batches** - `lists.shuffle(0..n)` each epoch, then slices of `BATCH`. Each
  step rebuilds the graph for its batch only, so the tape holds one batch instead
  of the whole dataset;
- **margin loss** - `relu(1 - y*score)`, averaged over the batch. This is where
  v2's `relu` finally earns its place in a real model rather than a gradient check;
- **L2 regularization** - `alpha * sum(p^2)`, using v2's `powc`;
- **a decaying learning rate**, as micrograd's demo does.

## The batch size mattered more than the network size

The first version used `BATCH = 20` and plateaued at 90% accuracy, with the loss
bouncing between 0.25 and 0.51 - the signature of steps that are too large for the
gradient's noise. Two fixes reached 100%:

| Change | Accuracy | Time |
| --- | --- | --- |
| `BATCH = 20`, 8-8 network | 0.90 | 10s |
| `BATCH = 20`, 16-16 network | 1.00 | 30s |
| **`BATCH = 10`, 8-8 network** | **1.00** | **11s** |

Halving the batch doubles the number of updates per epoch at the same total node
cost, which is the cheaper of the two fixes by a factor of three. Lowering the
learning rate instead did nothing - 1.0, 0.5 and 0.2 all plateaued at 0.90, because
the problem was the number of steps, not their size.

## What this costs, and why there is a v5

One batch of 10 samples builds **2313 nodes**. A run is 25 epochs x 10 batches =
250 steps, so roughly 580,000 node constructions, each walked twice more by
`backward` - once to zero every gradient, once to propagate. That is about 10
seconds of wall clock for a network with 105 parameters.

Nothing here is wrong, but three things are now obviously wasteful, and they are
what [v5](../README.md#editions) is about:

- `backward` zeroes the **entire** tape on every call, including the 105 parameter
  nodes it is about to overwrite anyway;
- `resetTo` copies the surviving prefix with `lists.slice` rather than truncating;
- every constant - the `1.0` in the margin, the `1/n` scale, `alpha` - costs a
  throwaway leaf node plus a full `Mul` node.

Run `jennifer profile classify.j` to see where the time actually goes before
changing any of it.

## Files

| File              | What                                                                  |
| ----------------- | --------------------------------------------------------------------- |
| `autograd.j`      | the engine - unchanged since v2                                       |
| `nn.j`            | neuron / layer / MLP, now with per-layer activations                  |
| `moons.j`         | the two-moons dataset generator - no engine dependency                |
| `main.j`          | the engine demos - unchanged                                          |
| `mlp.j`           | v3's finale - unchanged, still runs on the extended `nn.j`            |
| `classify.j`      | two-moons classification with mini-batch SGD                          |
| `autograd_test.j` | engine tests (12)                                                     |
| `nn_test.j`       | network tests (13)                                                    |
| `moons_test.j`    | dataset tests (7)                                                     |

## Run it

```sh
jennifer run classify.j         # two moons, ~10 seconds
jennifer run mlp.j              # v3's finale, still here
jennifer run main.j             # the engine demos

jennifer test autograd_test.j
jennifer test nn_test.j
jennifer test moons_test.j
```

```
$ jennifer run classify.j
two moons: 100 samples, 50 positive
MLP 2 -> 8 -> 8 -> 1 (relu, linear out) with 105 parameters

  epoch 0: rate=1.000000  accuracy=0.850000
  epoch 5: rate=0.820000  accuracy=0.910000
  epoch 10: rate=0.640000  accuracy=0.970000
  epoch 15: rate=0.460000  accuracy=0.990000
  epoch 20: rate=0.280000  accuracy=1.000000

final accuracy: 1.000000
```

Seeded with `math.randSeed(7)`, so those numbers are reproducible.
