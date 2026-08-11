# demo-micrograd v3 - a neuron and an MLP

micrograd's `nn.py`: a neuron is `tanh(sum(w_i * x_i) + b)`, a layer is a list of
neurons, and a stack of layers is an MLP. The finale trains a 3 -> 4 -> 4 -> 1
network on the four examples from Karpathy's demo.

Part of [demo-micrograd](../README.md). Read [v2](../v2/) first.

**The engine did not change.** `autograd.j` is byte-identical to v2:

```sh
diff ../v2/autograd.j autograd.j && echo "identical"
```

That is the point of this edition. A tape that knows about five operations and
nothing else turns out to be all a neural network needs; the network lives
entirely in a new file on top of it.

## The design

`nn.j` holds three structs, and none of them holds a number:

```jennifer
def struct Neuron { w as list of int, b as int };   # tape indices
def struct Layer  { neurons as list of Neuron };
def struct Mlp    { layers as list of Layer };
```

A `Neuron` is a bundle of **tape indices**. The values live in `tape`, so value
semantics stop being a problem: copying a `Neuron` copies a few ints, and the copy
still addresses the same nodes. This is the same trick as v1's `Node.a` / `Node.b`,
one level up.

The forward pass returns indices too - `mlpForward` hands back a `list of int`, not
a list of floats - so its output can be fed straight into `sub`, `powc` and the
rest to build a loss.

## The training loop

The parameters are the **leading leaves** of the tape. `mlpNew` is called before
anything else exists, so it lays down parameter nodes at indices `0 .. P-1`, and
every step is then:

```jennifer
resetTo($numParams);      # drop last step's graph, keep the parameters
... forward, build the loss ...
backward($total);
sgdStep($params, $rate);
```

`testParamsAreTheLeadingNodes` pins that invariant down: build a network and the
tape must contain the parameters and nothing else. If construction ever appended a
scratch node, `resetTo(numParams)` would start truncating live parameters instead
of the graph, and the failure would look like a mysteriously bad optimizer rather
than a layout bug.

The tape is rebuilt from scratch every epoch - 362 nodes for this network - and
never grows across the run. `mlp.j` prints the node count so you can watch it stay
flat.

## Two Jennifer details worth knowing

**`include` has no include guard.** `mlp.j` includes `nn.j`, and `nn.j` includes
`autograd.j`. Including *both* `nn.j` and `autograd.j` from one program would
splice the engine in twice and fail on duplicate definitions. So a program includes
either the engine or the network layer, never both.

**A splice is one namespace.** Because `include` is textual, `nn.j`'s parameter
names and `mlp.j`'s globals share a scope, and a method may not shadow a global.
`nn.j` uses the good names (`xs`, `ps`, `lr`) for its parameters, so the demo
renames its own globals to `samples`, `params`, `rate`. It reads as a small
courtesy in the demo; it is really the splice model showing through.

## Files

| File              | What                                                                  |
| ----------------- | --------------------------------------------------------------------- |
| `autograd.j`      | the engine - unchanged from v2                                        |
| `nn.j`            | neuron / layer / MLP; includes the engine                             |
| `main.j`          | the engine demos - unchanged from v2                                  |
| `mlp.j`           | the finale: train the 3 -> 4 -> 4 -> 1 network                        |
| `autograd_test.j` | engine tests - unchanged from v2 (12 tests)                           |
| `nn_test.j`       | network tests (8 tests)                                               |

## Run it

```sh
jennifer run main.j             # the engine demos
jennifer run mlp.j              # train the MLP

jennifer test autograd_test.j   # engine tests
jennifer test nn_test.j         # network tests
```

```
$ jennifer run mlp.j
MLP 3 -> 4 -> 4 -> 1 with 41 parameters
  epoch 0: loss=5.038039  (tape: 362 nodes)
  epoch 20: loss=0.048104  (tape: 362 nodes)
  ...
predictions (target in brackets)
  0.966672   [1.0]
  -0.974074  [-1.0]
  -0.946394  [-1.0]
  0.949201   [1.0]
```

The run is seeded with `math.randSeed(1)`, so those numbers are reproducible.
