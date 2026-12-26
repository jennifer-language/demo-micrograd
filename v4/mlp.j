#!/usr/bin/env -S jennifer run
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * The micrograd finale: train a 3 -> 4 -> 4 -> 1 MLP on four examples.
 *
 * The same tiny binary classification Karpathy's demo notebook ends on. The point
 * is not the task - it is that nothing in the engine had to change to run a real
 * network. The tape does not know what a neuron is.
 *
 * Run with `jennifer run mlp.j`.
 *
 * @module mlp
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see nn.j
 */

include "nn.j";
use io;

# A fixed seed keeps the run reproducible - the numbers below are the same on
# every machine, which is what lets CI check them.
math.randSeed(1);

# ============================================================================
# Build the network FIRST, so its parameters are the leading tape nodes and
# survive every resetTo() below.
# ============================================================================
def net as Mlp init mlpNew(3, [4, 4, 1]);
def params as list of int init mlpParams($net);
def numParams as int init len($params);

io.printf("MLP 3 -> 4 -> 4 -> 1 with %d parameters\n", $numParams);

def samples as list of list of float init [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0]
];
def targets as list of float init [1.0, -1.0, -1.0, 1.0];

# ============================================================================
# Train. Each epoch rebuilds the whole loss graph on top of the parameters:
# forward every example, sum the squared errors, one backward pass, one step.
# ============================================================================
def rate as float init 0.05;
def epoch as int init 0;
while ($epoch < 100) {
    resetTo($numParams); # keep the parameters, drop the graph
    def total as int init leaf(0.0);
    def s as int init 0;
    while ($s < len($samples)) {
        def inputs as list of int init [];
        def k as int init 0;
        while ($k < len($samples[$s])) {
            $inputs[] = leaf($samples[$s][$k]);
            $k = $k + 1;
        }
        def out as list of int init mlpForward($net, $inputs);
        def target as int init leaf($targets[$s]);
        def diff as int init sub($out[0], $target);
        $total = add($total, powc($diff, 2.0)); # squared error, via v2's pow
        $s = $s + 1;
    }
    backward($total);
    sgdStep($params, $rate);
    if ($epoch % 20 == 0) {
        io.printf("  epoch %d: loss=%f  (tape: %d nodes)\n", $epoch, valueOf($total), len($tape));
    }
    $epoch = $epoch + 1;
}

# ============================================================================
# Predict. One last forward pass on the trained parameters.
# ============================================================================
resetTo($numParams);
io.printf("\npredictions (target in brackets)\n");
def s2 as int init 0;
while ($s2 < len($samples)) {
    def inputs as list of int init [];
    def k2 as int init 0;
    while ($k2 < len($samples[$s2])) {
        $inputs[] = leaf($samples[$s2][$k2]);
        $k2 = $k2 + 1;
    }
    def out as list of int init mlpForward($net, $inputs);
    io.printf("  %f   [%f]\n", valueOf($out[0]), $targets[$s2]);
    $s2 = $s2 + 1;
}
