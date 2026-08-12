# demo-micrograd v7 - concurrency

Split a batch across workers, sum what they return. The data race that makes this
delicate in most languages is not avoided here - it cannot be expressed.

Part of [demo-micrograd](../README.md). Read [v5](../v5/) first; v6 is optional.

## Why this is safe by construction

`spawn` deep-copies its enclosing scope at launch, and that includes the global
`tape`. Each worker therefore gets a **private arena**: it can `resetTo`, build its
shard's graph, run `backward` and read gradients with none of it visible to the
parent or to its siblings.

`testSpawnGetsPrivateTape` states it directly - the worker appends five nodes and
sees a tape of six, while the parent, which had one node before the spawn, still
has one after:

```jennifer
resetTo(0);
def anchor as int init leaf(1.0);
def worker as task of int init spawn { return growTape(5); };
testing.assertEqual(task.wait($worker), 6);   # the worker's own tape
testing.assertEqual(leaf(0.0), 1);            # the parent's, untouched
```

This is the same property that forced the arena design back in v1, paying off from
the other side. Value semantics made a shared mutable graph impossible, so nodes
became integer indices into one global list. Now value semantics make that global
list *private per task*, so sharding it needs no locks at all.

A worker returns a `list of float` of parameter gradients - never tape indices,
which would be meaningless in another task's arena.

## Correctness first

```
1 worker vs 4 workers
  loss 130.854910805263  vs  130.854910805263
  worst gradient difference: 1.5987211554602254e-14
```

Close, and **not bit-identical** - which is worth stating precisely, because the
first draft of `par.j` claimed the two "must agree exactly". They don't. Each
worker sums its own samples before the shard totals are added together, and
floating-point addition is not associative, so sharding re-associates the sum.
That is reassociation, not error, but the docblock was wrong until the measurement
corrected it.

## What it actually buys: about 1.4x

```
2 -> 8 -> 8 -> 1 over 100 samples
  1 worker(s):   260 ms  (1.00 x)
  2 worker(s):   202 ms  (1.29 x)
  4 worker(s):   184 ms  (1.41 x)
  8 worker(s):   234 ms  (1.11 x)

2 -> 16 -> 16 -> 1 over 150 samples
  1 worker(s):  1400 ms  (1.00 x)
  4 worker(s):   927 ms  (1.51 x)
  8 worker(s):  1066 ms  (1.31 x)
```

Eight cores, and the best result is 1.5x. Eight workers are *slower* than four.

The obvious guess - "too little work per worker" - is wrong, and the second table
is what rules it out: a model with 14x the work per gradient scales the same. So
the ceiling is not the workload size.

## The real cost: `spawn` copies the scope, not the task's inputs

The program ends with a control. The same pure-arithmetic loop, no allocation and
nothing it needs from scope, split four ways:

```
control: pure arithmetic, nothing to copy
  1 worker(s):  2205 ms  (1.00 x)
  4 worker(s):  1114 ms  (1.98 x)
```

1.98x - but the same function in a small standalone program gets **4.18x** on this
machine. Same iterations, same core count. The difference is everything else that
happens to be live when `spawn` runs.

A controlled experiment, identical work in both halves, one global added between
them:

| scope at the `spawn` | sequential | parallel | speedup |
| --- | --- | --- | --- |
| tiny | 1634 ms | 391 ms | **4.18x** |
| one 200k-float global live | 1634 ms | 570 ms | **2.87x** |

The sequential time is unchanged, so the whole difference is in the spawn path -
and `burn` never touches the ballast. **The deep copy is charged on what is live,
not on what the task uses.** That is the price of "no shared memory, ever", and it
is what caps the gradient tables above: by the time a shard runs, the arena, both
datasets and both networks are all in scope to be copied.

The practical reading: data parallelism here pays when a worker's compute clearly
exceeds the cost of copying the live scope - and the way to help it is to keep less
alive at the spawn point, not to add workers.

## The same code on `jennifer-tiny`: a 25x loss

Jennifer ships two binaries from one source - the default Go build and
`jennifer-tiny`, the TinyGo one. On sequential work they are the same speed;
v5's `classify.j` takes 8.97 s on `jennifer` and 9.08 s on `jennifer-tiny`.

Then run this edition on it:

```
2 -> 8 -> 8 -> 1 over 100 samples          2 -> 16 -> 16 -> 1 over 150 samples
  1 worker(s):   271 ms  (1.00 x)            1 worker(s):   1791 ms  (1.00 x)
  2 worker(s):   807 ms  (0.34 x)            2 worker(s):   6154 ms  (0.29 x)
  4 worker(s):   586 ms  (0.46 x)            4 worker(s):  11902 ms  (0.15 x)
  8 worker(s):  1345 ms  (0.20 x)            8 worker(s):  40388 ms  (0.04 x)
```

Every extra worker makes it worse, and the larger model collapses: **40 seconds
where one worker took 1.8** - with the runtime saying so out loud,

```
GC Warning: Repeated allocation of very large block (appr. size 25832 KiB):
	May lead to memory leak and poor performance
```

which is the per-spawn scope copy, seen from the allocator's side.

Two things stack up. TinyGo's scheduler is **cooperative and single-threaded**, so
`spawn` gives concurrency but no parallelism - the control loop measures 1.00x on
`jennifer-tiny` against 4.18x on `jennifer`. And its conservative GC handles the
repeated multi-megabyte copies far worse, so the cost that merely capped the speedup
on the Go build becomes superlinear here. You pay for the copy and get nothing back.

The same source, the same language version, one word of difference in the command -
and data parallelism goes from a 1.5x win to a 25x loss. This is what the two
binaries are: not a size optimization with the same behaviour, but different
runtimes. Measure on the one you will ship.

(The test overlays only run on the default binary - `jennifer-tiny test` reports
that testing is a development feature and stops. So `jennifer-tiny` is for running
the programs, not for checking them.)

## And it made training worse

```
training: 40 full-batch epochs, 4 workers
final accuracy: 0.9 in 4890 ms  (v5, mini-batch and sequential: 1.0)
```

Faster per step, worse per run. Sharding a batch parallelises **one gradient**, so
using it naturally pushes you toward full-batch descent - and this problem prefers
many small steps to few large ones. v4 already measured that: batch 10 beat batch
20, and lowering the learning rate did not rescue it. Parallelism made each of 40
steps cheaper; v5 took 250 cheaper-still steps and reached 1.00.

Nothing here is an argument against data parallelism. It is an argument that
"faster gradient" and "faster training" are different claims, and this project
measures the one it makes.

## Files

| File | What |
| ---- | ---- |
| `par.j` | `ShardResult`, `shardResult`, `shardsOf`, `reduceShards`, `batchGradient`, `applyGradients` |
| `parallel.j` | correctness, both scaling tables, the control, and the training run |
| `par_test.j` | 7 tests, including the private-tape property |
| everything else | unchanged from v6 |

## Run it

```sh
jennifer run parallel.j       # ~16s
jennifer test par_test.j

jennifer-tiny run parallel.j  # ~100s, and worth seeing once
```

## A trap worth knowing

Building a second network without clearing the arena first fails with an
out-of-bounds tape index:

```
runtime error: list index 19906 out of bounds (len 340)
```

`keep` means *how many leading nodes are parameters*, so a model's parameters have
to start at index 0. The second model was laid down after the first one's, and
`resetTo(keep)` then truncated live parameters instead of the graph. `resetTo(0)`
between models fixes it: **one arena, one model at a time.** This is the failure
`testParamsAreTheLeadingNodes` was written to catch back in v3, met in the wild.
