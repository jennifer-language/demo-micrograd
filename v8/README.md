# demo-micrograd v8 - forward-mode AD

Seven editions took the tape for granted. This one builds autodiff **without** a
tape, and the comparison explains why the other seven have one.

Part of [demo-micrograd](../README.md). Read [v1](../v1/) first; the rest is
optional.

## Dual numbers

A dual number is a value paired with a derivative, `v + d*eps`, where `eps` is an
infinitesimal with `eps*eps = 0`. Multiply two of them and the algebra does the
work:

```
(a.v + a.d*eps) * (b.v + b.d*eps)
  = a.v*b.v + (a.d*b.v + a.v*b.d)*eps + a.d*b.d*eps^2
  = a.v*b.v + (a.d*b.v + a.v*b.d)*eps
```

The `eps^2` term vanishes, and what is left in the `eps` slot is the product rule.
It was not programmed in; it fell out.

```jennifer
def struct Dual { v as float, d as float };

func dMul(a as Dual, b as Dual) {
    return Dual{v: $a.v * $b.v, d: $a.d * $b.v + $a.v * $b.d};
}
```

`dual.j` is that struct and eleven functions over it. **No arena, no node indices,
no `resetTo`, no backward pass, no global state at all** - `testForwardModeLeavesNoTape`
asserts that a full forward-mode gradient leaves the tape exactly as it found it.

Note what this does to the language fight from v1. A `Dual` is small and never
mutated, so value semantics are exactly right for it - copying on every call is
what you want. The obstacle that forced the whole arena design never comes up,
because forward mode has nothing to remember.

## Both engines, same answers

`modes.j` includes *both* engines and defines each computation twice. On v1's
gradient check:

```
forward mode (3 passes, one per input)     reverse mode (1 pass, all at once)
  df/dx = -0.0005447496928315809             df/dx = -0.0005447496928315809
  df/dw = 0.0003631664618877206              df/dw = 0.0003631664618877206
  df/db = 0.0001815832309438603              df/db = 0.0001815832309438603

  identical: true
```

Not "close" - `modes_test.j` compares them with `assertEqual`, exact float
equality, and it passes. Two implementations sharing no struct, no function, and
not even the direction the derivative travels, landing on the same bits. One test
also pins a value to arithmetic done on paper, since two implementations can agree
by sharing a misconception.

## The cost, in both directions

**Many inputs, one output** - the training shape. A neuron of `n` weights:

| n | forward | reverse |
| --- | --- | --- |
| 20 | 5 ms | 0 ms |
| 50 | 27 ms | 2 ms |
| 100 | 104 ms | 3 ms |
| 200 | **421 ms** | **7 ms** |

Forward mode needs one complete pass per input, and each pass is itself O(n), so
the total is quadratic - the times quadruple as `n` doubles. Reverse mode builds
the graph once and walks it back once: linear. At n=200 it is 60x ahead, and the
gap keeps widening.

**One input, many outputs** - the same shape turned around. `y_j = tanh(x * c_j)`:

| m | forward | reverse |
| --- | --- | --- |
| 20 | 0 ms | 5 ms |
| 50 | 0 ms | 30 ms |
| 100 | 0 ms | 133 ms |
| 200 | **1 ms** | **566 ms** |

Now it is reverse mode paying per output - one `backward` each, over a graph that
grows with `m` - while forward mode answers everything in a single pass, because
the derivative rode along with each value as it was computed.

The rule behind both tables: **cost scales with the number of seeds you need.**
Forward mode seeds an input; reverse mode seeds an output. Pick whichever side of
your function is narrower.

Training is the extreme case of the first table - millions of parameters, one
scalar loss - which is why every training framework is reverse mode, and why the
first seven editions of this project are too.

## What the tape is actually for

Forward mode needs no memory of the pass: once a value has been consumed, it can
be forgotten, because its derivative already travelled onward with it. Reverse
mode cannot do that. The derivative flows the other way, so every intermediate
value has to still be there when the backward pass arrives.

That is the tape. It is not an implementation detail of v1's arena design - it is
the **inherent memory cost of running the chain rule backwards**, and the price
reverse mode pays for getting every input's derivative in one pass:

|  | passes | memory |
| --- | --- | --- |
| forward | one per input | O(1) |
| reverse | one per output | O(graph) |

v5 spent its whole edition shaving that memory cost. v8 shows what you would be
giving up to avoid it entirely.

## Files

| File | What |
| ---- | ---- |
| `dual.j` | the forward-mode engine: `Dual` plus eleven pure functions, no dependencies |
| `modes.j` | each computation defined twice, once per engine; includes both |
| `forward.j` | the agreement check and both cost tables |
| `dual_test.j` | 9 tests over the dual arithmetic |
| `modes_test.j` | 5 tests that the two engines agree |
| everything else | unchanged from v7 |

## Run it

```sh
jennifer run forward.j
jennifer test dual_test.j
jennifer test modes_test.j
```
