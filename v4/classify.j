#!/usr/bin/env -S jennifer run
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Two-moons classification with mini-batch SGD - micrograd's demo notebook.
 *
 * The pieces that are new in v4:
 *
 *   * a **real dataset** (`moons.j`) instead of four hand-written examples;
 *   * **mini-batches** - each step rebuilds the graph for a random subset, so the
 *     tape holds one batch rather than the whole dataset;
 *   * a **margin loss** `relu(1 - y*score)` with **L2 regularization**, which is
 *     what makes the relu and pow ops from v2 earn their place;
 *   * a **decaying learning rate**.
 *
 * Run with `jennifer run classify.j`.
 *
 * @module classify
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see moons.j
 * @see nn.j
 */

include "nn.j";
include "moons.j";
use io;
use lists;

# Seeded so the whole run is reproducible; CI checks the final accuracy.
math.randSeed(7);

def const SAMPLES as int init 100;
def const NOISE as float init 0.1;
def const BATCH as int init 10;
def const EPOCHS as int init 25;
def const ALPHA as float init 0.0001; # L2 regularization strength

def data as Dataset init makeMoons(SAMPLES, NOISE);
io.printf("two moons: %d samples, %d positive\n", len($data.ys), countPositive($data));

# The network is built before anything else touches the tape, so its parameters
# are the leading nodes and survive every resetTo() below.
def net as Mlp init mlpNewClassifier(2, [8, 8, 1]);
def params as list of int init mlpParams($net);
def numParams as int init len($params);
io.printf("MLP 2 -> 8 -> 8 -> 1 (relu, linear out) with %d parameters\n\n", $numParams);

# ============================================================================
# Train. One step per mini-batch: rebuild the graph for that batch only, add the
# regularizer, one backward pass, one SGD step on every parameter.
# ============================================================================
def epoch as int init 0;
while ($epoch < EPOCHS) {
    # A fresh shuffle each epoch, so batches are not the same partition twice.
    def order as list of int init lists.shuffle(0..len($data.ys));

    def start as int init 0;
    while ($start < len($order)) {
        def stop as int init $start + BATCH;
        if ($stop > len($order)) {
            $stop = len($order);
        }
        def batch as list of int init $order[$start..$stop];

        resetTo($numParams);

        # --- data loss: mean over the batch of relu(1 - y * score) ------------
        def one as int init leaf(1.0);
        def sum as int init leaf(0.0);
        def bi as int init 0;
        while ($bi < len($batch)) {
            def si as int init $batch[$bi];
            def inputs as list of int init [leaf($data.xs[$si][0]), leaf($data.xs[$si][1])];
            def out as list of int init mlpForward($net, $inputs);
            def y as int init leaf($data.ys[$si]);
            def margin as int init reluOp(sub($one, mul($y, $out[0])));
            $sum = add($sum, $margin);
            $bi = $bi + 1;
        }
        def scale as int init leaf(1.0 / len($batch));
        def dataLoss as int init mul($sum, $scale);

        # --- L2 regularization: alpha * sum(p^2) -----------------------------
        def reg as int init leaf(0.0);
        def pi as int init 0;
        while ($pi < $numParams) {
            $reg = add($reg, powc($params[$pi], 2.0));
            $pi = $pi + 1;
        }
        def total as int init add($dataLoss, mul(leaf(ALPHA), $reg));

        backward($total);

        # Decay the step size across training, as micrograd's demo does.
        def rate as float init 1.0 - 0.9 * $epoch / EPOCHS;
        sgdStep($params, $rate);

        $start = $stop;
    }

    if ($epoch % 5 == 0) {
        io.printf(
            "  epoch %d: rate=%f  accuracy=%f\n",
            $epoch,
            1.0 - 0.9 * $epoch / EPOCHS,
            accuracyOf($net, $data, $numParams));
    }
    $epoch = $epoch + 1;
}

io.printf("\nfinal accuracy: %f\n", accuracyOf($net, $data, $numParams));

/**
 * Measures accuracy over a whole dataset.
 *
 * A prediction is correct when the score and the label share a sign. The graph is
 * rebuilt one sample at a time and thrown away, so this never grows the tape.
 *
 * @param m {Mlp} the network
 * @param d {Dataset} the samples to score
 * @param keep {int} how many leading tape nodes are parameters
 * @return {float} the fraction of samples classified correctly
 */
func accuracyOf(m as Mlp, d as Dataset, keep as int) {
    def right as int init 0;
    def k as int init 0;
    while ($k < len($d.ys)) {
        resetTo($keep);
        def inputs as list of int init [leaf($d.xs[$k][0]), leaf($d.xs[$k][1])];
        def out as list of int init mlpForward($m, $inputs);
        def score as float init valueOf($out[0]);
        if (($score > 0.0) == ($d.ys[$k] > 0.0)) {
            $right = $right + 1;
        }
        $k = $k + 1;
    }
    resetTo($keep);
    return $right / len($d.ys);
}
