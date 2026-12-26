# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Tests for the data-parallel layer in `par.j`.
 *
 * The overlay splices par.j in front, which includes nn.j and so autograd.j.
 *
 * Run with `jennifer test par_test.j`.
 *
 * @module par_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see par.j
 */

use testing;
use task;
use math;

/**
 * Checks the property the whole edition rests on: a spawned task's tape is its
 * own.
 *
 * The worker appends five nodes and sees a tape of six; the parent, which had one
 * node before the spawn, still has one afterwards. Nothing was synchronised and
 * nothing was locked - `spawn` deep-copies its scope, and the global arena is part
 * of that scope.
 *
 * @return {null}
 */
func testSpawnGetsPrivateTape() {
    resetTo(0);
    def anchor as int init leaf(1.0);
    testing.assertEqual($anchor, 0); # the parent's only node

    def worker as task of int init spawn {
        return growTape(5);
    };
    def seenByWorker as int init task.wait($worker);

    testing.assertEqual($seenByWorker, 6); # 1 anchor + 5 appended
    testing.assertEqual(leaf(0.0), 1); # the parent still had only the anchor
}

/**
 * Helper for `testSpawnGetsPrivateTape`: appends nodes and reports the tape size.
 *
 * @param n {int} how many nodes to append
 * @return {int} the tape length as this task sees it
 */
func growTape(n as int) {
    def k as int init 0;
    while ($k < $n) {
        leaf(1.0 * $k);
        $k = $k + 1;
    }
    return len($tape);
}

/**
 * Checks that sharding covers every index exactly once, with balanced sizes.
 *
 * @return {null}
 */
func testShardsCoverEverything() {
    def chunks as list of list of int init shardsOf(0..10, 3);
    testing.assertEqual(len($chunks), 3);
    testing.assertEqual(len($chunks[0]), 4); # remainder goes to the first shards
    testing.assertEqual(len($chunks[1]), 3);
    testing.assertEqual(len($chunks[2]), 3);

    def seen as list of int init [];
    def c as int init 0;
    while ($c < len($chunks)) {
        def k as int init 0;
        while ($k < len($chunks[$c])) {
            $seen[] = $chunks[$c][$k];
            $k = $k + 1;
        }
        $c = $c + 1;
    }
    testing.assertEqual(len($seen), 10);
    def i as int init 0;
    while ($i < 10) {
        testing.assertEqual($seen[$i], $i); # order preserved, nothing duplicated
        $i = $i + 1;
    }
}

/**
 * Checks that asking for more shards than samples produces no empty shard.
 *
 * An empty shard would `backward` over a graph with no loss term in it.
 *
 * @return {null}
 */
func testShardsAreNeverEmpty() {
    def chunks as list of list of int init shardsOf(0..3, 8);
    testing.assertEqual(len($chunks), 3);
    def c as int init 0;
    while ($c < len($chunks)) {
        testing.assertTrue(len($chunks[$c]) > 0);
        $c = $c + 1;
    }
}

/**
 * Checks that summing shard results adds losses and gradients element-wise.
 *
 * @return {null}
 */
func testReduceShardsSums() {
    def parts as list of ShardResult init [
        ShardResult{loss: 1.5, grads: [1.0, 2.0]},
        ShardResult{loss: 0.5, grads: [10.0, 20.0]}
    ];
    def total as ShardResult init reduceShards($parts, 2);
    testing.assertEqual($total.loss, 2.0);
    testing.assertEqual($total.grads[0], 11.0);
    testing.assertEqual($total.grads[1], 22.0);
}

/**
 * Checks that a sharded gradient matches the inline one.
 *
 * To within reassociation: each worker sums its own samples before the shard
 * totals are added, and floating-point addition is not associative, so this is a
 * tolerance rather than an equality.
 *
 * @return {null}
 */
func testShardedGradientMatchesInline() {
    math.randSeed(5);
    resetTo(0);
    def netw as Mlp init mlpNewClassifier(2, [4, 1]);
    def prm as list of int init mlpParams($netw);
    def numP as int init len($prm);
    def pts as list of list of float init [
        [0.5, 0.2],
        [-0.3, 0.8],
        [1.1, -0.4],
        [0.0, 0.0],
        [-0.9, -0.6]
    ];
    def labels as list of float init [1.0, -1.0, 1.0, -1.0, 1.0];
    def every as list of int init 0..5;

    def inline as ShardResult init batchGradient($netw, $prm, $numP, $pts, $labels, $every, 1);
    def split as ShardResult init batchGradient($netw, $prm, $numP, $pts, $labels, $every, 3);

    testing.assertTrue(math.abs($inline.loss - $split.loss) < 1.0e-12);
    def k as int init 0;
    while ($k < $numP) {
        testing.assertTrue(math.abs($inline.grads[$k] - $split.grads[$k]) < 1.0e-12);
        $k = $k + 1;
    }
}

/**
 * Checks that computing a gradient in parallel leaves the parent's tape alone.
 *
 * After the workers are done, the parent's arena must still hold its parameters
 * and nothing else - the shard graphs were built somewhere else entirely.
 *
 * @return {null}
 */
func testParallelGradientLeavesParentTapeClean() {
    math.randSeed(6);
    resetTo(0);
    def netw as Mlp init mlpNewClassifier(2, [3, 1]);
    def prm as list of int init mlpParams($netw);
    def numP as int init len($prm);
    def pts as list of list of float init [[0.4, 0.1], [-0.2, 0.7], [0.9, -0.3]];
    def labels as list of float init [1.0, -1.0, 1.0];

    def before as float init valueOf($prm[0]);
    def result as ShardResult init batchGradient($netw, $prm, $numP, $pts, $labels, 0..3, 3);

    testing.assertEqual(leaf(0.0), $numP); # only parameters remain
    testing.assertEqual(valueOf($prm[0]), $before); # and they were not updated
    testing.assertEqual(len($result.grads), $numP);
}

/**
 * Checks that applying a gradient vector moves the parameters as a plain SGD step
 * would.
 *
 * @return {null}
 */
func testApplyGradientsSteps() {
    resetTo(0);
    def p1 as int init leaf(2.0);
    def p2 as int init leaf(-1.0);
    def prm as list of int init [$p1, $p2];

    applyGradients($prm, [4.0, 8.0], 0.5); # scale halves each gradient
    testing.assertEqual(gradOf($p1), 2.0);
    testing.assertEqual(gradOf($p2), 4.0);

    sgdStep($prm, 0.1);
    testing.assertEqual(valueOf($p1), 2.0 - 0.1 * 2.0);
    testing.assertEqual(valueOf($p2), -1.0 - 0.1 * 4.0);
}
