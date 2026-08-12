# demo-micrograd v6 - seeing it

Five editions of describing the tape in prose. This one draws it.

Part of [demo-micrograd](../README.md). Read [v5](../v5/) first.

Nothing in the engine changed - `autograd.j`, `nn.j` and `moons.j` are byte-identical
to v5. This edition is one new file that reads the tape and one that renders it.

## The graph is the tape

`tapeToDot()` walks the arena and emits Graphviz DOT with the
[`dot`](https://jennifer-lang.dev/modules/dot.html) module. For
`tanh(x*w + b)` - the expression v1's Demo 1 gradient-checks - the whole tape is
six nodes:

```dot
"n0" [label="#0 Leaf\ndata 2.0000\ngrad -0.0005", shape="box"];
"n3" [label="#3 Mul\ndata -6.0000\ngrad 0.0002", shape="ellipse"];
...
"n0" -> "n3";
"n1" -> "n3";
"n3" -> "n4";
```

Every node label carries its **index**, and that is the point. Read the edges:
`n0 -> n3`, `n1 -> n3`, `n3 -> n4`, `n4 -> n5`. They all run from a lower index to
a higher one, because a node is always appended after its operands. That single
observation is what v1 claimed in prose and what lets `backward` be one reverse
loop with no topological sort.

`tapeIsTopological()` checks the same property in code rather than by eye, and
`graph_test.j` asserts it over an MLP forward pass - the engine's guarantee has to
survive whatever is built on top of it.

Rendered with Graphviz, the same six nodes look like this:

![the tape as a graph](tape.svg)

```sh
jennifer run viz.j              # writes tape.dot
dot -Tsvg tape.dot > tape.svg   # Graphviz lays it out
```

The `.dot` file is plain text and worth reading on its own. This project emits the
description and lets Graphviz do layout - reimplementing graph layout would be a
different project. `tape.svg` is committed so it renders here; regenerate it with
the command above after changing the expression in `viz.j`.

## What the network learned

![training loss](loss.svg)

![decision boundary](boundary.svg)

Both come from the [`plot`](https://jennifer-lang.dev/modules/plot.html) module,
which writes self-contained SVG - no external renderer, no image library.

The boundary chart is worth a note. It does not shade the plane: it walks each
column of a grid, finds where the network's score **crosses zero**, and
interpolates between the two samples that straddle it. Those crossings *are* the
boundary, found by evaluating the model rather than by any contouring code. The
first version did shade the plane, and it was worse in two ways - 143 KB of SVG
instead of 12 KB, and it rendered as vertical stripes, because a plot marker is a
fixed pixel size and does not tile.

Note the stray boundary points at the bottom left, away from any data. They are
honest: nothing constrains the model where it has never seen a sample, and a
picture shows that immediately where an accuracy number hides it.

## Files

| File | What |
| ---- | ---- |
| `graph.j` | `tapeToDot`, `tapeIsTopological`, `lossChart`, `boundaryChart`; includes `nn.j` |
| `viz.j` | writes `tape.dot`, `loss.svg`, `boundary.svg` |
| `graph_test.j` | 8 tests over the emitted DOT and SVG structure |
| everything else | unchanged from v5 |

`boundaryChart` takes plain `list of list of float` coordinates rather than a
`Dataset`, so `graph.j` needs no dependency on `moons.j` - a chart should not care
where its points came from. The first draft did take a `Dataset`, which worked only
because `viz.j` happened to include both files; `graph_test.j` failed with
`unknown struct type "Dataset"` and made the accidental coupling obvious.

## Run it

```sh
jennifer run viz.j              # regenerates all three artifacts (~12s)
jennifer test graph_test.j

dot -Tsvg tape.dot > tape.svg   # optional, needs Graphviz
```

The generated files are committed so they render in this README; `viz.j` rewrites
them in place.

## A Jennifer note

Two things cost time here, both worth knowing:

- **`%f|prec=4`, not `%f[|prec=4]`.** The `[...]` in the reference's
  `%verb[|key=value]` notation marks the modifiers as *optional* - it is not part
  of the syntax. Written with brackets, the format string prints literally.
- **Truncating with `strings.substring(s, 0, 7)` is a runtime error** when `s` is
  shorter than 7 characters, which `"2.0"` is. Format to a precision instead of
  cutting a string to a width.
