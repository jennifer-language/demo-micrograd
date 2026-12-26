#!/usr/bin/env -S jennifer run
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.31.0

/**
 * Draws the three pictures this project has been describing in words.
 *
 *   * `tape.dot`      - the computation graph of `tanh(x*w + b)`, the same
 *                       expression v1's Demo 1 gradient-checks;
 *   * `loss.svg`      - the two-moons training loss, epoch by epoch;
 *   * `boundary.svg`  - what the trained network actually learned.
 *
 * Run with `jennifer run viz.j`, then `dot -Tsvg tape.dot > tape.svg` if you have
 * Graphviz. The `.dot` file is text and readable on its own.
 *
 * @module viz
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see graph.j
 */

include "graph.j";
include "moons.j";
use io;
use fs;
use lists;

math.randSeed(7);

# ============================================================================
# 1. The graph of tanh(x*w + b) - small enough to read every node.
# ============================================================================
resetTo(0);
def xNode as int init leaf(2.0);
def wNode as int init leaf(-3.0);
def bNode as int init leaf(1.0);
def outNode as int init tanhOp(add(mul($xNode, $wNode), $bNode));
backward($outNode);

io.printf("tanh(x*w + b) built %d nodes\n", len($tape));
io.printf("every edge points forward in index order: %t\n", tapeIsTopological());

def dotSource as string init tapeToDot();
def dotFile as fs.File init fs.open("tape.dot", "write");
fs.writeString($dotFile, $dotSource);
fs.close($dotFile);
io.printf("wrote tape.dot (%d bytes)\n", len($dotSource));

# ============================================================================
# 2. Train on two moons, recording the loss, then draw both charts.
# ============================================================================
def const SAMPLES as int init 100;
def const NOISE as float init 0.1;
def const BATCH as int init 10;
def const EPOCHS as int init 25;
def const ALPHA as float init 0.0001;

def data as Dataset init makeMoons(SAMPLES, NOISE);
def net as Mlp init mlpNewClassifier(2, [8, 8, 1]);
def params as list of int init mlpParams($net);
def numParams as int init len($params);

def lossHistory as list of float init [];
def epoch as int init 0;
while ($epoch < EPOCHS) {
    def order as list of int init lists.shuffle(0..len($data.ys));
    def epochLoss as float init 0.0;
    def batches as int init 0;

    def start as int init 0;
    while ($start < len($order)) {
        def stop as int init $start + BATCH;
        if ($stop > len($order)) {
            $stop = len($order);
        }
        def batch as list of int init $order[$start..$stop];

        resetTo($numParams);
        def sum as int init leaf(0.0);
        def bi as int init 0;
        while ($bi < len($batch)) {
            def si as int init $batch[$bi];
            def inputs as list of int init [leaf($data.xs[$si][0]), leaf($data.xs[$si][1])];
            def scores as list of int init mlpForward($net, $inputs);
            def margin as int init reluOp(addc(mulc($scores[0], -$data.ys[$si]), 1.0));
            $sum = add($sum, $margin);
            $bi = $bi + 1;
        }
        def total as int init mulc($sum, 1.0 / len($batch));
        backward($total);
        def rate as float init 1.0 - 0.9 * $epoch / EPOCHS;
        sgdStepDecay($params, $rate, ALPHA);

        $epochLoss = $epochLoss + valueOf($total);
        $batches = $batches + 1;
        $start = $stop;
    }
    $lossHistory[] = $epochLoss / $batches;
    $epoch = $epoch + 1;
}

io.printf(
    "trained %d epochs, loss %f -> %f\n",
    EPOCHS,
    $lossHistory[0],
    $lossHistory[len($lossHistory) - 1]);

plot.writeFile("loss.svg", lossChart($lossHistory, "two moons: mean batch loss"));
io.printf("wrote loss.svg\n");

plot.writeFile("boundary.svg", boundaryChart($net, $data.xs, $data.ys, $numParams, 45));
io.printf("wrote boundary.svg\n");
