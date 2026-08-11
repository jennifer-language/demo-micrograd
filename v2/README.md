# demo-micrograd v1 - the minimal engine

The first edition: a scalar reverse-mode autodiff engine with five operations and
nothing else. Start here.

Part of [demo-micrograd](../README.md); see the root README for the other
editions.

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

## Why it is not a straight port

micrograd's elegance comes from two things Jennifer deliberately does **not** have:

- **Closures** - each micrograd `Value` stores a `_backward` closure capturing its
  operands. Jennifer's `func` is a handle to a top-level method with no capture.
- **Shared mutable objects** - micrograd's graph is a DAG of shared `Value` nodes
  that accumulate gradient through every path. Jennifer has **value semantics**:
  structs and lists are copied on assignment, so a node cannot be shared and mutated
  from two places.

So this engine uses the design real autodiff libraries reach for when they cannot
(or do not want to) rely on shared references: a **flat arena / tape**.

## The design

Everything lives in one global list, `tape`. A value is a `Node`; it refers to its
operands by **integer index**, never by a struct reference:

```jennifer
def enum Op { Leaf, Add, Sub, Mul, Tanh };

def struct Node { data as float, grad as float, op as Op, a as int, b as int };

def tape as list of Node init [];
```

- **Forward** appends nodes (`leaf`, `add`, `mul`, `tanhOp`, ...). Each op reads its
  operands' `data` out of the tape and records `(op, a, b)`.
- **Backward** is a single reverse pass. The trick: a node is always appended
  *after* its operands, so the tape is already in topological order - iterating it
  from the last index to the first **is** reverse-topological order, with no sort.
  Each node's gradient is pushed to its operands with a `match` on the op:

  ```jennifer
  match ($n.op) {
      when Mul {
          accum($n.a, $tape[$n.b].data * $n.grad);
          accum($n.b, $tape[$n.a].data * $n.grad);
      }
      when Tanh { accum($n.a, (1.0 - $n.data * $n.data) * $n.grad); }
      ...
  }
  ```

That is the whole idea: **an op enum + a tape replaces the closure per node, and
integer indices replace shared references.** `match`'s exhaustiveness check even
guarantees every op has a backward rule.

Two Jennifer facts make it ergonomic: a top-level method can mutate a program
global in place (so the ops append to `tape` directly), and a chained lvalue
`$tape[i].grad = $tape[i].grad + g` accumulates gradient by index.

A visual explanation of the micrograd algorithm can be found at
https://lxb12123.github.io/microgpt-3d-tutorial/02-autograd/.

## Files

| File              | What                                                                  |
| ----------------- | --------------------------------------------------------------------- |
| `autograd.j`      | the engine (arena, ops, `backward`, `sgd`) - `include`d, not imported |
| `main.j`          | Demo 1 (gradient check) + Demo 2 (fit a line with SGD)                |
| `autograd_test.j` | a `jennifer test` overlay                                             |

`autograd.j` is `include`d (a textual splice) rather than `import`ed as a module,
because a module top level is declarations-only - it cannot hold the mutable global
`tape` the arena needs.

## Run it

```sh
jennifer run main.j             # the two demos
jennifer test autograd_test.j   # the gradient-check tests
```
