# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * Tests for the neuron / layer / MLP layer in `nn.j`.
 *
 * The overlay splices nn.j in front, which in turn includes autograd.j, so both
 * the network builders and the engine are reachable by bare name. Each test calls
 * `resetTo(0)` first, because the tape is a single global arena.
 *
 * A `Neuron` is only a bundle of tape indices, so a test can build one by hand out
 * of known leaves instead of relying on the random initializer - that is what most
 * of these tests do.
 *
 * Run with `jennifer test nn_test.j`.
 *
 * @module nn_test
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see nn.j
 */

use testing;

/**
 * Checks the parameter count of micrograd's demo network.
 *
 * 3 -> 4 -> 4 -> 1 is `4*(3+1) + 4*(4+1) + 1*(4+1)` = 41 parameters.
 *
 * @return {null}
 */
func testMlpParamCount() {
    resetTo(0);
    def net as Mlp init mlpNew(3, [4, 4, 1]);
    testing.assertEqual(len(mlpParams($net)), 41);
}

/**
 * Checks the invariant the training loop depends on: the parameters are exactly
 * the leading nodes of the tape, in order.
 *
 * If construction ever appended a non-parameter node, `resetTo(numParams)` would
 * start truncating live parameters instead of the graph.
 *
 * @return {null}
 */
func testParamsAreTheLeadingNodes() {
    resetTo(0);
    def net as Mlp init mlpNew(2, [2, 1]);
    def prm as list of int init mlpParams($net);
    testing.assertEqual(len($prm), 9); # 2*(2+1) + 1*(2+1)
    # a fresh node's index is the tape's current length, so this asserts that
    # construction appended parameters and nothing else
    testing.assertEqual(leaf(0.0), 9);
    def k as int init 0;
    while ($k < len($prm)) {
        testing.assertEqual($prm[$k], $k);
        $k = $k + 1;
    }
}

/**
 * Checks a hand-built neuron's forward value: `tanh(w*x + b)`.
 *
 * @return {null}
 */
func testNeuronForwardValue() {
    resetTo(0);
    def wi as int init leaf(2.0);
    def bi as int init leaf(0.5);
    def n as Neuron init Neuron{w: [$wi], b: $bi};
    def xi as int init leaf(3.0);
    def y as int init neuronForward($n, [$xi]);
    testing.assertEqual(valueOf($y), math.tanh(6.5)); # 2*3 + 0.5
}

/**
 * Checks the gradients a neuron pushes to its weight, bias and input.
 *
 * With `y = tanh(w*x + b)` and `d = 1 - y^2`: dy/dw = d*x, dy/db = d, dy/dx = d*w.
 *
 * @return {null}
 */
func testNeuronBackward() {
    resetTo(0);
    def wi as int init leaf(2.0);
    def bi as int init leaf(0.5);
    def n as Neuron init Neuron{w: [$wi], b: $bi};
    def xi as int init leaf(3.0);
    def y as int init neuronForward($n, [$xi]);
    backward($y);
    def t as float init valueOf($y);
    def d as float init 1.0 - $t * $t;
    testing.assertEqual(gradOf($wi), $d * 3.0);
    testing.assertEqual(gradOf($bi), $d);
    testing.assertEqual(gradOf($xi), $d * 2.0);
}

/**
 * Checks that a layer produces one output per neuron and an MLP one per final
 * layer neuron.
 *
 * @return {null}
 */
func testForwardShapes() {
    resetTo(0);
    def net as Mlp init mlpNew(3, [4, 4, 2]);
    def numParams as int init len(mlpParams($net));
    def inputs as list of int init [leaf(1.0), leaf(2.0), leaf(3.0)];
    testing.assertEqual(len(layerForward($net.layers[0], $inputs)), 4);
    resetTo($numParams);
    def again as list of int init [leaf(1.0), leaf(2.0), leaf(3.0)];
    testing.assertEqual(len(mlpForward($net, $again)), 2);
}

/**
 * Checks that rebuilding the graph leaves the parameters untouched.
 *
 * This is the whole training loop in miniature: build a graph, throw it away with
 * `resetTo(numParams)`, and find the parameters still there with their values
 * intact and their gradients zeroed.
 *
 * @return {null}
 */
func testResetKeepsParameters() {
    resetTo(0);
    def net as Mlp init mlpNew(2, [1]);
    def prm as list of int init mlpParams($net);
    def before as float init valueOf($prm[0]);

    def inputs as list of int init [leaf(1.0), leaf(1.0)];
    def out as list of int init mlpForward($net, $inputs);
    backward($out[0]);
    testing.assertNotEqual(gradOf($prm[0]), 0.0);

    resetTo(len($prm));
    testing.assertEqual(leaf(0.0), len($prm)); # the graph is gone, parameters are not
    testing.assertEqual(valueOf($prm[0]), $before);
    testing.assertEqual(gradOf($prm[0]), 0.0);
}

/**
 * Checks that one SGD step moves every parameter against its gradient.
 *
 * @return {null}
 */
func testSgdStepMovesEveryParameter() {
    resetTo(0);
    def net as Mlp init mlpNew(2, [1]);
    def prm as list of int init mlpParams($net);
    def inputs as list of int init [leaf(1.0), leaf(1.0)];
    def out as list of int init mlpForward($net, $inputs);
    backward($out[0]);

    def before as list of float init [];
    def grads as list of float init [];
    def k as int init 0;
    while ($k < len($prm)) {
        $before[] = valueOf($prm[$k]);
        $grads[] = gradOf($prm[$k]);
        $k = $k + 1;
    }
    sgdStep($prm, 0.1);
    $k = 0;
    while ($k < len($prm)) {
        testing.assertEqual(valueOf($prm[$k]), $before[$k] - 0.1 * $grads[$k]);
        $k = $k + 1;
    }
}

/**
 * Checks that training actually reduces the loss on micrograd's demo data.
 *
 * A short run, seeded so it is reproducible: ten epochs must leave the loss lower
 * than it started.
 *
 * @return {null}
 */
func testTrainingReducesLoss() {
    math.randSeed(1);
    resetTo(0);
    def net as Mlp init mlpNew(3, [4, 1]);
    def prm as list of int init mlpParams($net);
    def numParams as int init len($prm);
    def first as float init 0.0;
    def last as float init 0.0;

    def epoch as int init 0;
    while ($epoch < 10) {
        resetTo($numParams);
        def inputs as list of int init [leaf(2.0), leaf(3.0), leaf(-1.0)];
        def out as list of int init mlpForward($net, $inputs);
        def target as int init leaf(1.0);
        def loss as int init powc(sub($out[0], $target), 2.0);
        backward($loss);
        sgdStep($prm, 0.1);
        if ($epoch == 0) {
            $first = valueOf($loss);
        }
        $last = valueOf($loss);
        $epoch = $epoch + 1;
    }
    testing.assertTrue($last < $first);
}

/**
 * Checks each activation against its definition, on one hand-built neuron.
 *
 * The sum is `2*(-3) + 0.5 = -5.5`, chosen negative so relu has something to
 * clamp.
 *
 * @return {null}
 */
func testActivations() {
    resetTo(0);
    def wi as int init leaf(2.0);
    def bi as int init leaf(0.5);
    def n as Neuron init Neuron{w: [$wi], b: $bi};
    def xi as int init leaf(-3.0);

    testing.assertEqual(valueOf(neuronForwardAct($n, [$xi], Act.Linear)), -5.5);
    testing.assertEqual(valueOf(neuronForwardAct($n, [$xi], Act.Relu)), 0.0);
    testing.assertEqual(valueOf(neuronForwardAct($n, [$xi], Act.Tanh)), math.tanh(-5.5));
    testing.assertEqual(valueOf(neuronSum($n, [$xi])), -5.5);
}

/**
 * Checks that the classifier builder uses relu hidden layers and a linear output.
 *
 * @return {null}
 */
func testClassifierLayerActivations() {
    resetTo(0);
    def net as Mlp init mlpNewClassifier(2, [3, 3, 1]);
    testing.assertTrue($net.layers[0].act == Act.Relu);
    testing.assertTrue($net.layers[1].act == Act.Relu);
    testing.assertTrue($net.layers[2].act == Act.Linear);
}

/**
 * Checks that `mlpNew` is still tanh everywhere, as it was in v3.
 *
 * @return {null}
 */
func testMlpNewStaysAllTanh() {
    resetTo(0);
    def net as Mlp init mlpNew(2, [3, 1]);
    testing.assertTrue($net.layers[0].act == Act.Tanh);
    testing.assertTrue($net.layers[1].act == Act.Tanh);
}

/**
 * Checks the reason the output layer is linear: its score is unbounded.
 *
 * A margin loss needs `y * score` to be able to exceed 1. A tanh output cannot
 * reach 1 at all, so the same network could never drive the margin to zero.
 *
 * @return {null}
 */
func testLinearOutputIsUnbounded() {
    resetTo(0);
    def wi as int init leaf(5.0);
    def bi as int init leaf(0.0);
    def n as Neuron init Neuron{w: [$wi], b: $bi};
    def xi as int init leaf(2.0);
    testing.assertEqual(valueOf(neuronForwardAct($n, [$xi], Act.Linear)), 10.0);
    testing.assertTrue(valueOf(neuronForwardAct($n, [$xi], Act.Tanh)) < 1.0);
}

/**
 * Checks that relu blocks the gradient through an inactive unit in a network.
 *
 * A neuron whose sum is negative must leave its weights with zero gradient - the
 * dead-unit behaviour that makes relu networks train differently from tanh ones.
 *
 * @return {null}
 */
func testInactiveReluBlocksGradient() {
    resetTo(0);
    def wi as int init leaf(-2.0);
    def bi as int init leaf(0.0);
    def n as Neuron init Neuron{w: [$wi], b: $bi};
    def xi as int init leaf(3.0);
    def out as int init neuronForwardAct($n, [$xi], Act.Relu);
    backward($out);
    testing.assertEqual(valueOf($out), 0.0);
    testing.assertEqual(gradOf($wi), 0.0);
    testing.assertEqual(gradOf($bi), 0.0);
}

/**
 * Checks that weight decay matches an explicit L2 graph, parameter for parameter.
 *
 * `sgdStepDecay` claims to be identical to adding `alpha * sum(p^2)` to the loss
 * and stepping. This builds both and compares, which is the only thing that makes
 * dropping the L2 graph safe.
 *
 * @return {null}
 */
func testWeightDecayMatchesL2Graph() {
    def alpha as float init 0.01;
    def rate as float init 0.1;

    # --- reference: the regularizer as real nodes on the tape ----------------
    math.randSeed(11);
    resetTo(0);
    def refNet as Mlp init mlpNew(2, [2, 1]);
    def refPrm as list of int init mlpParams($refNet);
    def refInputs as list of int init [leaf(0.7), leaf(-0.4)];
    def refOut as list of int init mlpForward($refNet, $refInputs);
    def reg as int init leaf(0.0);
    def r as int init 0;
    while ($r < len($refPrm)) {
        $reg = add($reg, powc($refPrm[$r], 2.0));
        $r = $r + 1;
    }
    def refTotal as int init add($refOut[0], mulc($reg, $alpha));
    backward($refTotal);
    sgdStep($refPrm, $rate);
    def expected as list of float init [];
    $r = 0;
    while ($r < len($refPrm)) {
        $expected[] = valueOf($refPrm[$r]);
        $r = $r + 1;
    }

    # --- same network and inputs, decay applied in the step instead ----------
    math.randSeed(11);
    resetTo(0);
    def net as Mlp init mlpNew(2, [2, 1]);
    def prm as list of int init mlpParams($net);
    def inputs as list of int init [leaf(0.7), leaf(-0.4)];
    def out as list of int init mlpForward($net, $inputs);
    backward($out[0]);
    sgdStepDecay($prm, $rate, $alpha);

    def k as int init 0;
    while ($k < len($prm)) {
        testing.assertTrue(math.abs(valueOf($prm[$k]) - $expected[$k]) < 1.0e-12);
        $k = $k + 1;
    }
}

/**
 * Checks that weight decay with `alpha = 0` is exactly a plain SGD step.
 *
 * @return {null}
 */
func testZeroDecayIsPlainSgd() {
    resetTo(0);
    def p as int init leaf(2.0);
    def q as int init mulc($p, 3.0);
    backward($q);
    def before as float init valueOf($p);
    def g as float init gradOf($p);
    sgdStepDecay([$p], 0.5, 0.0);
    testing.assertEqual(valueOf($p), $before - 0.5 * $g);
}
