# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Tests for the DOT and SVG rendering in `graph.j`.
 *
 * The overlay splices graph.j in front, which includes nn.j and so autograd.j.
 * These assert the *structure* of the emitted text - node ids, edge direction,
 * shapes - not its exact bytes, so Graphviz attribute ordering is free to change.
 *
 * Run with `jennifer test graph_test.j`.
 *
 * @module graph_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see graph.j
 */

use testing;
use strings;

/**
 * Checks that the tape's ordering property holds for a real graph.
 *
 * @return {null}
 */
func testTapeIsTopological() {
    resetTo(0);
    def a1 as int init leaf(2.0);
    def b1 as int init leaf(-3.0);
    def c1 as int init leaf(1.0);
    def yy as int init tanhOp(add(mul($a1, $b1), $c1));
    backward($yy);
    testing.assertTrue(tapeIsTopological());
}

/**
 * Checks that a network's graph is topologically ordered too.
 *
 * The engine's guarantee has to survive whatever builds on top of it, so this
 * runs the check over an MLP forward pass rather than a hand-built expression.
 *
 * @return {null}
 */
func testNetworkGraphIsTopological() {
    resetTo(0);
    def netw as Mlp init mlpNew(2, [3, 1]);
    def numP as int init len(mlpParams($netw));
    def inp as list of int init [leaf(0.5), leaf(-0.5)];
    def outs as list of int init mlpForward($netw, $inp);
    backward($outs[0]);
    testing.assertTrue(tapeIsTopological());
    testing.assertTrue(len($tape) > $numP);
}

/**
 * Checks the emitted DOT for a two-node graph: header, ids, and edge direction.
 *
 * The edge must run operand -> result, which is low index -> high index.
 *
 * @return {null}
 */
func testDotStructure() {
    resetTo(0);
    def a1 as int init leaf(3.0);
    def b1 as int init leaf(4.0);
    def prod as int init mul($a1, $b1);
    backward($prod);

    def txt as string init tapeToDot();
    testing.assertContains($txt, "digraph \"tape\"");
    testing.assertContains($txt, "\"n0\"");
    testing.assertContains($txt, "\"n1\"");
    testing.assertContains($txt, "\"n2\"");
    testing.assertContains($txt, "\"n0\" -> \"n2\"");
    testing.assertContains($txt, "\"n1\" -> \"n2\"");
    # never the other way round
    testing.assertFalse(strings.contains($txt, "\"n2\" -> \"n0\""));
}

/**
 * Checks that leaves render as boxes and operations as ellipses.
 *
 * @return {null}
 */
func testDotShapes() {
    resetTo(0);
    def a1 as int init leaf(3.0);
    def sq as int init powc($a1, 2.0);
    backward($sq);

    def txt as string init tapeToDot();
    testing.assertContains($txt, "shape=\"box\"");
    testing.assertContains($txt, "shape=\"ellipse\"");
}

/**
 * Checks that a node's label carries its index, op, value and gradient.
 *
 * @return {null}
 */
func testDotLabels() {
    resetTo(0);
    def a1 as int init leaf(3.0);
    def b1 as int init leaf(4.0);
    def prod as int init mul($a1, $b1);
    backward($prod);

    def txt as string init tapeToDot();
    testing.assertContains($txt, "#0 Leaf");
    testing.assertContains($txt, "#2 Mul");
    testing.assertContains($txt, "data 12.0000"); # 3 * 4
    testing.assertContains($txt, "grad 4.0000"); # d(a*b)/da = b
}

/**
 * Checks that a constant-folded node shows the constant it folded.
 *
 * @return {null}
 */
func testDotShowsFoldedConstant() {
    resetTo(0);
    def a1 as int init leaf(3.0);
    def scaled as int init mulc($a1, 2.5);
    backward($scaled);
    testing.assertContains(tapeToDot(), "MulC 2.5");
}

/**
 * Checks that the loss chart is a self-contained SVG document.
 *
 * @return {null}
 */
func testLossChartIsSvg() {
    def svgText as string init lossChart([1.0, 0.5, 0.25], "test");
    testing.assertContains($svgText, "<svg");
    testing.assertContains($svgText, "</svg>");
    testing.assertContains($svgText, "test");
}

/**
 * Checks that the boundary chart evaluates the model and leaves the tape as it
 * found it.
 *
 * A tiny grid keeps this fast; the point is that scoring thousands of grid
 * points must not grow the arena.
 *
 * @return {null}
 */
func testBoundaryChartLeavesTapeClean() {
    math.randSeed(2);
    resetTo(0);
    def netw as Mlp init mlpNewClassifier(2, [3, 1]);
    def numP as int init len(mlpParams($netw));
    # hand-made points, so this test needs nothing from moons.j
    def pts as list of list of float init [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]];
    def labels as list of float init [-1.0, -1.0, 1.0, 1.0];

    def svgText as string init boundaryChart($netw, $pts, $labels, $numP, 6);
    testing.assertContains($svgText, "<svg");
    testing.assertEqual(leaf(0.0), $numP); # nothing but parameters left behind
}

/**
 * Checks that a multi-line node label uses the DOT newline escape, not a literal
 * backslash.
 *
 * The `dot` module's escaper turns a real newline into the two-character DOT
 * escape `\n`, and separately doubles any real backslash. Emitting `\n` from
 * Jennifer therefore produces `\\n` in the file, which Graphviz draws as the
 * characters `\n` inside the label instead of breaking the line. The fix is to put
 * a real newline in the label and let the module escape it.
 *
 * Raw strings ('...') here, so the backslashes are literal and the assertion says
 * exactly what it means.
 *
 * @return {null}
 */
func testDotLabelsUseNewlineEscape() {
    resetTo(0);
    def a1 as int init leaf(3.0);
    def b1 as int init leaf(4.0);
    def prod as int init mul($a1, $b1);
    backward($prod);

    def txt as string init tapeToDot();
    testing.assertContains($txt, '\ndata '); # the DOT line break
    testing.assertFalse(strings.contains($txt, '\\n')); # never a doubled backslash
}
