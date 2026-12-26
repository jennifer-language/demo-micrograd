# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Cross-validation: two independent engines must produce the same derivatives.
 *
 * The overlay splices modes.j, which includes both `dual.j` (no tape) and
 * `autograd.j` (nothing but tape). These tests are the most valuable in the
 * project, because nothing is shared between the two implementations - not a
 * struct, not a function, not the direction the derivative travels. Agreement to
 * the last bit is strong evidence that both are right.
 *
 * Run with `jennifer test modes_test.j`.
 *
 * @module modes_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see modes.j
 */

use testing;
use math;

/**
 * Checks that both engines agree on v1's gradient check, exactly.
 *
 * @return {null}
 */
func testBothEnginesAgreeOnDemoOne() {
    def fdx as Dual init tanhOfProduct(dSeed(2.0), dConst(-3.0), dConst(1.0));
    def fdw as Dual init tanhOfProduct(dConst(2.0), dSeed(-3.0), dConst(1.0));
    def fdb as Dual init tanhOfProduct(dConst(2.0), dConst(-3.0), dSeed(1.0));

    resetTo(0);
    def xn as int init leaf(2.0);
    def wn as int init leaf(-3.0);
    def bn as int init leaf(1.0);
    def fn as int init tanhOp(add(mul($xn, $wn), $bn));
    backward($fn);

    testing.assertEqual($fdx.v, valueOf($fn));
    testing.assertEqual($fdx.d, gradOf($xn));
    testing.assertEqual($fdw.d, gradOf($wn));
    testing.assertEqual($fdb.d, gradOf($bn));
}

/**
 * Checks that both engines agree on the full gradient of a many-input function.
 *
 * This is the training shape: forward mode pays one pass per weight to get what
 * reverse mode gets in one.
 *
 * @return {null}
 */
func testBothEnginesAgreeOnGradient() {
    def ws as list of float init [0.5, -1.25, 0.75, 2.0, -0.1];
    def cs as list of float init [1.0, 0.5, -2.0, 0.25, 3.0];

    def fwd as list of float init forwardGradient($ws, $cs);
    def rev as list of float init reverseGradient($ws, $cs);

    testing.assertEqual(len($fwd), len($ws));
    testing.assertEqual(len($rev), len($ws));
    def k as int init 0;
    while ($k < len($ws)) {
        testing.assertEqual($fwd[$k], $rev[$k]);
        $k = $k + 1;
    }
}

/**
 * Checks that both engines agree on the turned-around shape.
 *
 * One input, several outputs: forward mode answers in a single pass, reverse mode
 * needs one `backward` per output - and they land on the same numbers.
 *
 * @return {null}
 */
func testBothEnginesAgreeOnFanOut() {
    def cs as list of float init [0.5, 1.0, -1.5, 2.25];

    def fwd as list of float init forwardFanOut(0.7, $cs);
    def rev as list of float init reverseFanOut(0.7, $cs);

    testing.assertEqual(len($fwd), len($cs));
    def k as int init 0;
    while ($k < len($cs)) {
        testing.assertEqual($fwd[$k], $rev[$k]);
        $k = $k + 1;
    }
}

/**
 * Checks both engines against a derivative worked out by hand.
 *
 * Agreement between two implementations is only worth so much if both share a
 * misconception, so one value is pinned to arithmetic done on paper:
 * `d/dw tanh(w*c)` at `w = 0.5, c = 2.0` is `c * (1 - tanh(1)^2)`.
 *
 * @return {null}
 */
func testBothEnginesAgreeWithPenAndPaper() {
    def expected as float init 2.0 * (1.0 - math.tanh(1.0) * math.tanh(1.0));

    def fwd as list of float init forwardGradient([0.5], [2.0]);
    def rev as list of float init reverseGradient([0.5], [2.0]);

    testing.assertTrue(math.abs($fwd[0] - $expected) < 1.0e-12);
    testing.assertTrue(math.abs($rev[0] - $expected) < 1.0e-12);
}

/**
 * Checks that the forward-mode engine never touches the tape.
 *
 * The point of `dual.j` is that it has no arena. If a forward-mode call ever
 * appended a node, this would catch it.
 *
 * @return {null}
 */
func testForwardModeLeavesNoTape() {
    resetTo(0);
    def before as int init leaf(1.0); # index 0, so the tape holds exactly 1 node

    def ignored as list of float init forwardGradient([0.5, 1.5, -2.0], [1.0, 2.0, 3.0]);
    testing.assertEqual(len($ignored), 3);

    testing.assertEqual(leaf(0.0), 1); # still just that one node
    testing.assertEqual($before, 0);
}
