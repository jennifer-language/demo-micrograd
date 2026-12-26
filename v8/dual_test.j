# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Tests for the dual-number engine in `dual.j`.
 *
 * The overlay splices dual.j, which includes nothing at all - there is no tape to
 * reset between tests, and no global state to leak from one to the next. That is
 * itself the difference this edition is about.
 *
 * Run with `jennifer test dual_test.j`.
 *
 * @module dual_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see dual.j
 */

use testing;
use math;

/**
 * Checks the two constructors: a constant does not depend on the seed, the seed
 * depends on itself with derivative 1.
 *
 * @return {null}
 */
func testConstructors() {
    testing.assertEqual(dConst(3.0).v, 3.0);
    testing.assertEqual(dConst(3.0).d, 0.0);
    testing.assertEqual(dSeed(3.0).v, 3.0);
    testing.assertEqual(dSeed(3.0).d, 1.0);
}

/**
 * Checks the sum and difference rules.
 *
 * @return {null}
 */
func testAddSub() {
    def sum as Dual init dAdd(dSeed(2.0), dConst(5.0));
    testing.assertEqual($sum.v, 7.0);
    testing.assertEqual($sum.d, 1.0);

    def diff as Dual init dSub(dConst(5.0), dSeed(2.0));
    testing.assertEqual($diff.v, 3.0);
    testing.assertEqual($diff.d, -1.0);
}

/**
 * Checks the product rule, including the case where both operands carry a
 * derivative: `d/dx (x*x) = 2x`.
 *
 * @return {null}
 */
func testProductRule() {
    def scaled as Dual init dMul(dSeed(3.0), dConst(4.0));
    testing.assertEqual($scaled.v, 12.0);
    testing.assertEqual($scaled.d, 4.0);

    def squared as Dual init dMul(dSeed(3.0), dSeed(3.0));
    testing.assertEqual($squared.v, 9.0);
    testing.assertEqual($squared.d, 6.0); # 2x at x=3
}

/**
 * Checks the quotient rule: `d/dx (1/x) = -1/x^2`.
 *
 * @return {null}
 */
func testQuotientRule() {
    def inv as Dual init dDiv(dConst(1.0), dSeed(4.0));
    testing.assertEqual($inv.v, 0.25);
    testing.assertEqual($inv.d, -0.0625);
}

/**
 * Checks the power rule: `d/dx x^3 = 3x^2`.
 *
 * @return {null}
 */
func testPowerRule() {
    def cubed as Dual init dPow(dSeed(2.0), 3.0);
    testing.assertEqual($cubed.v, 8.0);
    testing.assertEqual($cubed.d, 12.0);
}

/**
 * Checks tanh, exp and log against their derivatives.
 *
 * @return {null}
 */
func testTranscendentals() {
    def th as Dual init dTanh(dSeed(0.5));
    testing.assertEqual($th.v, math.tanh(0.5));
    testing.assertEqual($th.d, 1.0 - math.tanh(0.5) * math.tanh(0.5));

    def ex as Dual init dExp(dSeed(1.5));
    testing.assertEqual($ex.v, math.exp(1.5));
    testing.assertEqual($ex.d, math.exp(1.5)); # its own derivative

    def lg as Dual init dLog(dSeed(4.0));
    testing.assertEqual($lg.v, math.ln(4.0));
    testing.assertEqual($lg.d, 0.25);
}

/**
 * Checks the rectifier on both sides of its kink and at zero.
 *
 * @return {null}
 */
func testRelu() {
    testing.assertEqual(dRelu(dSeed(3.0)).d, 1.0);
    testing.assertEqual(dRelu(dSeed(-3.0)).d, 0.0);
    testing.assertEqual(dRelu(dSeed(-3.0)).v, 0.0);
    testing.assertEqual(dRelu(dSeed(0.0)).d, 0.0); # nothing passes at exactly 0
}

/**
 * Checks that composition chains the derivatives.
 *
 * `f(x) = exp(ln(x))` is the identity, so `f'` must come back as exactly 1 - and
 * it does, because the two derivative factors are reciprocal.
 *
 * @return {null}
 */
func testChainRuleComposes() {
    def roundTrip as Dual init dExp(dLog(dSeed(2.5)));
    testing.assertTrue(math.abs($roundTrip.v - 2.5) < 1.0e-12);
    testing.assertTrue(math.abs($roundTrip.d - 1.0) < 1.0e-12);
}

/**
 * Checks a value reused on both sides of an operation.
 *
 * `f(x) = x * tanh(x)`, so `f' = tanh(x) + x*(1 - tanh(x)^2)`. Reverse mode needs
 * `accum` to add the two paths together; forward mode gets it for free, because
 * the derivative was carried along both of them from the start.
 *
 * @return {null}
 */
func testReusedValueAccumulates() {
    def x as Dual init dSeed(0.8);
    def f as Dual init dMul($x, dTanh($x));
    def t as float init math.tanh(0.8);
    testing.assertTrue(math.abs($f.v - 0.8 * $t) < 1.0e-12);
    testing.assertTrue(math.abs($f.d - ($t + 0.8 * (1.0 - $t * $t))) < 1.0e-12);
}
