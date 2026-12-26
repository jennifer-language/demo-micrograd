# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * The two-moons toy dataset: two interleaving half circles, one class each.
 *
 * The same shape as scikit-learn's `make_moons`, which is what micrograd's demo
 * notebook trains on. Two half circles offset so that neither class is linearly
 * separable from the other - a network needs a hidden layer to get it right, which
 * is exactly why it is the standard toy.
 *
 * Pure data: this file touches neither the tape nor the network, so a program can
 * include it alongside `nn.j` without splicing the engine twice.
 *
 * Labels are `-1.0` / `+1.0` rather than `0` / `1`, because the margin loss in
 * `classify.j` wants a sign.
 *
 * @module moons
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html
 */

use math;
use stats;

/**
 * A labelled dataset.
 *
 * @field xs {list of list of float} one row of features per sample
 * @field ys {list of float} one label per sample, `-1.0` or `+1.0`
 */
def struct Dataset {
    xs as list of list of float,
    ys as list of float
};

/**
 * Generates `n` two-moons samples.
 *
 * The lower moon is the arc `(cos t, sin t)` for `t` in `[0, pi]`, labelled `-1`;
 * the upper moon is that arc flipped and shifted, `(1 - cos t, 0.5 - sin t)`,
 * labelled `+1`. Gaussian noise of standard deviation `noise` is added to every
 * coordinate. Samples alternate between the classes, so any prefix of the dataset
 * is roughly balanced.
 *
 * Seed with `math.randSeed` first if the run needs to be reproducible - the noise
 * draws come from `stats.normalSample`, which honours it.
 *
 * @param n {int} how many samples to generate
 * @param noise {float} standard deviation of the Gaussian noise; 0.0 for clean arcs
 * @return {Dataset} the samples and their labels
 * @throws {Error} if `n` is less than 2
 */
func makeMoons(n as int, noise as float) {
    if ($n < 2) {
        throw Error{kind: "moons", message: "need at least 2 samples", file: "", line: 0, col: 0};
    }
    def half as int init $n // 2;
    def xs as list of list of float init [];
    def ys as list of float init [];
    def k as int init 0;
    while ($k < $half) {
        # t sweeps [0, pi] across the arc
        def t as float init math.PI * $k / ($half - 1);

        def lowerX as float init math.cos($t) + noiseOf($noise);
        def lowerY as float init math.sin($t) + noiseOf($noise);
        $xs[] = [$lowerX, $lowerY];
        $ys[] = -1.0;

        def upperX as float init 1.0 - math.cos($t) + noiseOf($noise);
        def upperY as float init 0.5 - math.sin($t) + noiseOf($noise);
        $xs[] = [$upperX, $upperY];
        $ys[] = 1.0;

        $k = $k + 1;
    }
    return Dataset{xs: $xs, ys: $ys};
}

/**
 * Draws one noise term.
 *
 * Split out so that `noise = 0.0` costs no random draw at all, which keeps a clean
 * dataset identical no matter what the seed is.
 *
 * @param sd {float} the standard deviation
 * @return {float} a sample from `Normal(0, sd)`, or exactly 0.0 when `sd` is 0.0
 */
func noiseOf(sd as float) {
    if ($sd == 0.0) {
        return 0.0;
    }
    return stats.normalSample(0.0, $sd);
}

/**
 * Counts how many labels in a dataset are positive.
 *
 * @param d {Dataset} the dataset
 * @return {int} how many samples carry the `+1.0` label
 */
func countPositive(d as Dataset) {
    def c as int init 0;
    def k as int init 0;
    while ($k < len($d.ys)) {
        if ($d.ys[$k] > 0.0) {
            $c = $c + 1;
        }
        $k = $k + 1;
    }
    return $c;
}
