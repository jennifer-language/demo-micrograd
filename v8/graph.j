# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Rendering the tape: the computation graph as Graphviz DOT, and training
 * results as SVG.
 *
 * Everything the earlier editions asserted in prose is visible here. A node is
 * appended after its operands, so every edge in the emitted graph points from a
 * *higher* index to a *lower* one - which is the same statement as "walking the
 * tape backwards is reverse-topological order", except you can look at it.
 *
 * Includes `nn.j` (and so `autograd.j`), because the decision-boundary helper
 * needs a network to evaluate. A program includes this file *instead of* the
 * engine or the network layer, never as well as - `include` is a textual splice
 * with no include guard.
 *
 * @module graph
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see nn.j
 * @see https://graphviz.org/doc/info/lang.html
 */

include "nn.j";
import "dot.j" as dot;
import "plot.j" as plot;
use io;
use convert;

/**
 * Names a node for the graph: its index and the operation that made it.
 *
 * The index is part of the label on purpose - reading them off the rendered
 * graph is what shows the ordering property.
 *
 * @param i {int} the node's tape index
 * @return {string} a label like `#7 Mul`
 */
func labelOf(i as int) {
    def n as Node init $tape[$i];
    def name as string init "?";
    match ($n.op) {
        when Leaf { $name = "Leaf"; }
        when Add { $name = "Add"; }
        when Sub { $name = "Sub"; }
        when Mul { $name = "Mul"; }
        when AddC { $name = "AddC {$n.c}"; }
        when MulC { $name = "MulC {$n.c}"; }
        when Tanh { $name = "Tanh"; }
        when Pow { $name = "Pow {$n.c}"; }
        when Log { $name = "Log"; }
        when Exp { $name = "Exp"; }
        when Relu { $name = "Relu"; }
    }
    return "#{$i} {$name}";
}

/**
 * Builds the DOT id for a node.
 *
 * @param i {int} the node's tape index
 * @return {string} the node's graph id
 */
func idOf(i as int) {
    return "n{$i}";
}

/**
 * Renders the whole tape as a Graphviz DOT graph.
 *
 * Leaves are drawn as boxes and operations as ellipses, each labelled with its
 * index, op, value and gradient. Edges run from operand to result, so the graph
 * reads bottom-up in the same direction the forward pass built it, and `rankdir`
 * is left to Graphviz's default.
 *
 * The output is text: render it with `dot -Tsvg tape.dot > tape.svg`. This module
 * deliberately does not lay the graph out - that is Graphviz's job.
 *
 * @return {string} the `.dot` source for the current tape
 */
func tapeToDot() {
    def g as dot.Graph init dot.digraph("tape");
    $g = dot.graphAttr($g, "rankdir", "BT");
    $g = dot.nodeAttr($g, "fontname", "monospace");
    $g = dot.nodeAttr($g, "fontsize", "10");

    def i as int init 0;
    while ($i < len($tape)) {
        def n as Node init $tape[$i];
        # %f|prec=N, not a fixed-width substring: a short value like "2.0" has
        # nothing to cut, and a slice past the end is a runtime error.
        def value as string init io.sprintf("%f|prec=4", $n.data);
        def grad as string init io.sprintf("%f|prec=4", $n.grad);
        def label as string init labelOf($i);
        def shape as string init "ellipse";
        match ($n.op) {
            when Leaf { $shape = "box"; }
            else {
            }
        }
        $g = dot.attributedNode(
            $g,
            idOf($i),
            {"label": "{$label}\ndata {$value}\ngrad {$grad}", "shape": $shape});
        $i = $i + 1;
    }

    # Edges point operand -> result, and because a node is always appended after
    # its operands, every edge runs from a lower index to a higher one.
    $i = 0;
    while ($i < len($tape)) {
        def n as Node init $tape[$i];
        if ($n.a >= 0) {
            $g = dot.edge($g, idOf($n.a), idOf($i));
        }
        if ($n.b >= 0) {
            $g = dot.edge($g, idOf($n.b), idOf($i));
        }
        $i = $i + 1;
    }
    return dot.render($g);
}

/**
 * Reports whether every edge on the tape points forward in index order.
 *
 * The property the whole design rests on, checked rather than asserted: if this
 * ever returned false, `backward`'s single reverse pass would visit a node before
 * one of its consumers and silently produce wrong gradients.
 *
 * @return {bool} true when every operand index is smaller than its node's index
 */
func tapeIsTopological() {
    def i as int init 0;
    while ($i < len($tape)) {
        def n as Node init $tape[$i];
        if ($n.a >= $i or $n.b >= $i) {
            return false;
        }
        $i = $i + 1;
    }
    return true;
}

/**
 * Plots a loss curve to SVG.
 *
 * @param losses {list of float} the loss after each recorded step
 * @param title {string} the chart title
 * @return {string} a self-contained `<svg>` document
 */
func lossChart(losses as list of float, title as string) {
    def steps as list of float init [];
    def k as int init 0;
    while ($k < len($losses)) {
        $steps[] = convert.toFloat($k);
        $k = $k + 1;
    }
    def opts as plot.Options init plot.defaults();
    $opts.title = $title;
    $opts.xLabel = "epoch";
    $opts.yLabel = "loss";
    $opts.legend = false;
    return plot.line($steps, $losses, $opts);
}

/**
 * The padded bounding box of a set of 2-D points.
 *
 * @field minX {float} left edge
 * @field maxX {float} right edge
 * @field minY {float} bottom edge
 * @field maxY {float} top edge
 */
def struct Bounds {
    minX as float,
    maxX as float,
    minY as float,
    maxY as float
};

/**
 * Computes the bounding box of some points, with a margin around it.
 *
 * @param xs {list of list of float} one `[x1, x2]` row per point
 * @param pad {float} margin added on every side
 * @return {Bounds} the padded box
 */
func boundsOf(xs as list of list of float, pad as float) {
    def bx as Bounds init Bounds{
        minX: $xs[0][0],
        maxX: $xs[0][0],
        minY: $xs[0][1],
        maxY: $xs[0][1]
    };
    def k as int init 0;
    while ($k < len($xs)) {
        if ($xs[$k][0] < $bx.minX) {
            $bx.minX = $xs[$k][0];
        }
        if ($xs[$k][0] > $bx.maxX) {
            $bx.maxX = $xs[$k][0];
        }
        if ($xs[$k][1] < $bx.minY) {
            $bx.minY = $xs[$k][1];
        }
        if ($xs[$k][1] > $bx.maxY) {
            $bx.maxY = $xs[$k][1];
        }
        $k = $k + 1;
    }
    $bx.minX = $bx.minX - $pad;
    $bx.maxX = $bx.maxX + $pad;
    $bx.minY = $bx.minY - $pad;
    $bx.maxY = $bx.maxY + $pad;
    return $bx;
}

/**
 * Finds the points where the network's score crosses zero.
 *
 * Walks each column of a grid bottom to top and, wherever the sign flips between
 * two consecutive samples, interpolates the crossing. That set of points *is* the
 * decision boundary - no contouring library, and far fewer points than shading
 * the whole plane (which also renders as stripes, since a plot marker is a fixed
 * pixel size and does not tile).
 *
 * Rebuilds the graph per grid point and drops it again, so the tape never grows.
 *
 * @param m {Mlp} the trained network
 * @param bx {Bounds} the region to scan
 * @param keep {int} how many leading tape nodes are parameters
 * @param steps {int} grid resolution per axis
 * @return {list of list of float} the crossings, as `[x, y]` rows
 */
func zeroCrossings(m as Mlp, bx as Bounds, keep as int, steps as int) {
    def found as list of list of float init [];
    def ix as int init 0;
    while ($ix < $steps) {
        def px as float init $bx.minX + ($bx.maxX - $bx.minX) * $ix / ($steps - 1);
        def prevScore as float init 0.0;
        def prevY as float init 0.0;
        def iy as int init 0;
        while ($iy < $steps) {
            def py as float init $bx.minY + ($bx.maxY - $bx.minY) * $iy / ($steps - 1);
            resetTo($keep);
            def inputs as list of int init [leaf($px), leaf($py)];
            def scored as list of int init mlpForward($m, $inputs);
            def score as float init valueOf($scored[0]);
            if ($iy > 0 and (($score > 0.0) != ($prevScore > 0.0))) {
                def t as float init $prevScore / ($prevScore - $score);
                $found[] = [$px, $prevY + ($py - $prevY) * $t];
            }
            $prevScore = $score;
            $prevY = $py;
            $iy = $iy + 1;
        }
        $ix = $ix + 1;
    }
    resetTo($keep);
    return $found;
}

/**
 * Plots a trained classifier's decision boundary to SVG.
 *
 * Walks a grid over the data's bounding box and keeps only the points where the
 * network's score crosses zero, interpolated between the two samples that
 * straddle it. Those crossings are the boundary itself - found by evaluating the
 * model, not by any contouring library - and the samples are drawn over them.
 *
 * Rebuilds the graph per grid point and drops it again, so the tape never grows.
 *
 * Takes plain coordinate lists rather than a `Dataset`, so this file needs no
 * dependency on `moons.j` - a chart should not care where its points came from.
 *
 * @param m {Mlp} the trained network
 * @param xs {list of list of float} one `[x1, x2]` row per sample
 * @param ys {list of float} one label per sample, negative or positive
 * @param keep {int} how many leading tape nodes are parameters
 * @param steps {int} grid resolution per axis
 * @return {string} a self-contained `<svg>` document
 */
func boundaryChart(
    m as Mlp,
    xs as list of list of float,
    ys as list of float,
    keep as int,
    steps as int) {
    def crossings as list of list of float init zeroCrossings(
        $m,
        boundsOf($xs, 0.25),
        $keep,
        $steps);
    def edgeX as list of float init [];
    def edgeY as list of float init [];
    def c as int init 0;
    while ($c < len($crossings)) {
        $edgeX[] = $crossings[$c][0];
        $edgeY[] = $crossings[$c][1];
        $c = $c + 1;
    }

    def sampleNegX as list of float init [];
    def sampleNegY as list of float init [];
    def samplePosX as list of float init [];
    def samplePosY as list of float init [];
    def k as int init 0;
    while ($k < len($ys)) {
        if ($ys[$k] > 0.0) {
            $samplePosX[] = $xs[$k][0];
            $samplePosY[] = $xs[$k][1];
        } else {
            $sampleNegX[] = $xs[$k][0];
            $sampleNegY[] = $xs[$k][1];
        }
        $k = $k + 1;
    }

    def sNeg as plot.Series init plot.points("class -1", $sampleNegX, $sampleNegY);
    $sNeg.color = "#cc3333";
    def sPos as plot.Series init plot.points("class +1", $samplePosX, $samplePosY);
    $sPos.color = "#3366cc";
    def edge as plot.Series init plot.points("boundary", $edgeX, $edgeY);
    $edge.color = "#444444";
    $edge.shape = "square";

    def opts as plot.Options init plot.defaults();
    $opts.title = "two moons: decision boundary";
    $opts.xLabel = "x1";
    $opts.yLabel = "x2";
    $opts.grid = false;
    $opts.hover = false;
    return plot.chart([$edge, $sNeg, $sPos], $opts);
}
