# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * The project's own tests - gradient checks against hand-derived derivatives.
 *
 * The overlay splices autograd.j in front, so the engine (leaf / add / mul / ...)
 * is reachable by bare name. Each test calls `resetTo(0)` first, because the tape
 * is a single global arena shared by every test in the file.
 *
 * Run with `jennifer test autograd_test.j`.
 *
 * @module autograd_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see autograd.j
 */

use testing;

/**
 * Checks the product rule: d(a*b)/da = b and d(a*b)/db = a.
 *
 * @return {null}
 */
func testMulGrad() {
    resetTo(0);
    def ai as int init leaf(3.0);
    def bi as int init leaf(4.0);
    def pi as int init mul($ai, $bi);
    backward($pi);
    testing.assertEqual(valueOf($pi), 12.0);
    testing.assertEqual(gradOf($ai), 4.0);
    testing.assertEqual(gradOf($bi), 3.0);
}

/**
 * Checks that a value used twice accumulates gradient from both paths.
 *
 * With `f = a*a`, df/da = 2a - the case that needs `accum` to add rather than
 * assign.
 *
 * @return {null}
 */
func testReusedNodeAccumulates() {
    resetTo(0);
    def ai as int init leaf(5.0);
    def f as int init mul($ai, $ai);
    backward($f);
    testing.assertEqual(valueOf($f), 25.0);
    testing.assertEqual(gradOf($ai), 10.0); # 2 * 5
}

/**
 * Checks that add / sub pass gradient through as +1 / -1 per operand.
 *
 * `(a+b) - b` cancels, so b's two contributions must sum to zero.
 *
 * @return {null}
 */
func testAddSubGrad() {
    resetTo(0);
    def ai as int init leaf(2.0);
    def bi as int init leaf(7.0);
    def s as int init sub(add($ai, $bi), $bi); # (a+b) - b = a
    backward($s);
    testing.assertEqual(valueOf($s), 2.0);
    testing.assertEqual(gradOf($ai), 1.0);
    testing.assertEqual(gradOf($bi), 0.0); # +1 from add, -1 from sub -> 0
}

/**
 * Checks tanh backprop: d/dx tanh(x) = 1 - tanh(x)^2.
 *
 * @return {null}
 */
func testTanhGrad() {
    resetTo(0);
    def xi as int init leaf(0.5);
    def yi as int init tanhOp($xi);
    backward($yi);
    def t as float init valueOf($yi);
    testing.assertEqual(gradOf($xi), 1.0 - $t * $t);
}
