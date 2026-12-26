# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Tests for the two-moons generator in `moons.j`.
 *
 * The overlay splices moons.j in front. Nothing here touches the tape - the
 * dataset is plain floats, independent of the engine.
 *
 * Run with `jennifer test moons_test.j`.
 *
 * @module moons_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see moons.j
 */

use testing;
use math;

/**
 * Checks the sample count and that the classes are balanced.
 *
 * Samples alternate between the two moons, so an even `n` splits exactly.
 *
 * @return {null}
 */
func testShapeAndBalance() {
    def d as Dataset init makeMoons(20, 0.0);
    testing.assertEqual(len($d.xs), 20);
    testing.assertEqual(len($d.ys), 20);
    testing.assertEqual(countPositive($d), 10);
    testing.assertEqual(len($d.xs[0]), 2); # two features per sample
}

/**
 * Checks that the noise-free lower moon is exactly the unit half circle.
 *
 * Every `-1` sample must satisfy `x^2 + y^2 = 1`, which pins down the geometry
 * rather than just the shape of the output.
 *
 * @return {null}
 */
func testCleanLowerMoonIsUnitCircle() {
    def d as Dataset init makeMoons(20, 0.0);
    def k as int init 0;
    while ($k < len($d.ys)) {
        if ($d.ys[$k] < 0.0) {
            def x as float init $d.xs[$k][0];
            def y as float init $d.xs[$k][1];
            testing.assertTrue(math.abs($x * $x + $y * $y - 1.0) < 1.0e-12);
            testing.assertTrue($y >= -1.0e-12); # upper half only
        }
        $k = $k + 1;
    }
}

/**
 * Checks that the noise-free upper moon is the lower one flipped and shifted.
 *
 * The upper arc is `(1 - cos t, 0.5 - sin t)`, so `(1-x)^2 + (0.5-y)^2 = 1`.
 *
 * @return {null}
 */
func testCleanUpperMoonIsShiftedCircle() {
    def d as Dataset init makeMoons(20, 0.0);
    def k as int init 0;
    while ($k < len($d.ys)) {
        if ($d.ys[$k] > 0.0) {
            def dx as float init 1.0 - $d.xs[$k][0];
            def dy as float init 0.5 - $d.xs[$k][1];
            testing.assertTrue(math.abs($dx * $dx + $dy * $dy - 1.0) < 1.0e-12);
        }
        $k = $k + 1;
    }
}

/**
 * Checks that a clean dataset does not consume randomness at all.
 *
 * `noiseOf` short-circuits on 0.0, so two clean datasets are identical even under
 * different seeds - which is what makes the geometry tests above deterministic.
 *
 * @return {null}
 */
func testCleanDataIgnoresSeed() {
    math.randSeed(1);
    def a as Dataset init makeMoons(10, 0.0);
    math.randSeed(999);
    def b as Dataset init makeMoons(10, 0.0);
    def k as int init 0;
    while ($k < len($a.ys)) {
        testing.assertEqual($a.xs[$k][0], $b.xs[$k][0]);
        testing.assertEqual($a.xs[$k][1], $b.xs[$k][1]);
        $k = $k + 1;
    }
}

/**
 * Checks that noise is applied, and that the same seed reproduces it exactly.
 *
 * @return {null}
 */
func testNoiseIsReproducible() {
    def clean as Dataset init makeMoons(10, 0.0);

    math.randSeed(4);
    def a as Dataset init makeMoons(10, 0.25);
    math.randSeed(4);
    def b as Dataset init makeMoons(10, 0.25);

    testing.assertEqual($a.xs[0][0], $b.xs[0][0]); # same seed, same noise
    testing.assertNotEqual($a.xs[0][0], $clean.xs[0][0]); # and it did move
}

/**
 * Checks that labels are only ever -1 or +1.
 *
 * The margin loss in `classify.j` multiplies by the label, so a stray 0 would
 * silently drop a sample from the loss.
 *
 * @return {null}
 */
func testLabelsAreSigns() {
    math.randSeed(3);
    def d as Dataset init makeMoons(30, 0.1);
    def k as int init 0;
    while ($k < len($d.ys)) {
        testing.assertTrue($d.ys[$k] == 1.0 or $d.ys[$k] == -1.0);
        $k = $k + 1;
    }
}

/**
 * Checks that too small a sample count is rejected rather than dividing by zero.
 *
 * @return {null}
 */
func testTooFewSamplesThrows() {
    testing.assertThrows("callWithOneSample", "moons");
}

/**
 * Helper for `testTooFewSamplesThrows`: asks for a dataset that cannot exist.
 *
 * @return {null}
 */
func callWithOneSample() {
    makeMoons(1, 0.0);
}
