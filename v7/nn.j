# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (C) 2026 mplx <mplx@jennifer-lang.dev>
# pragma-jennifer-version: >=0.29.0

/**
 * A neuron, a layer and an MLP on top of the tape engine in `autograd.j`.
 *
 * micrograd's `nn.py`, adapted to the arena design. The structs here hold **tape
 * indices**, never values: a `Neuron` is a list of weight indices plus a bias
 * index, and the numbers themselves live in `tape`. That is what makes value
 * semantics harmless - copying a `Neuron` copies a handful of ints, and both
 * copies still address the same nodes.
 *
 * The parameters are the leading leaves of the tape, so an MLP must be built
 * **before any other node exists**. A training step is then:
 *
 *     resetTo(numParams);   # drop last step's graph, keep the parameters
 *     ... build the loss ...
 *     backward(loss);
 *     ... sgd(p, lr) for each parameter ...
 *
 * Includes `autograd.j`, so a program includes this file *instead of* the engine,
 * not as well as it - `include` is a textual splice with no include guard.
 *
 * @module nn
 * @author mplx <mplx@jennifer-lang.dev>
 * @license MIT
 * @see autograd.j
 */

include "autograd.j";
use math;

/**
 * The nonlinearity a layer applies to `sum(w_i * x_i) + b`.
 *
 * `Linear` applies none, which is what an output layer wants when the loss needs
 * an unbounded score - a `Tanh` output can never reach a margin of 1.
 */
def enum Act {
    Tanh,
    Relu,
    Linear
};

/**
 * One neuron: `act(sum(w_i * x_i) + b)`.
 *
 * @field w {list of int} tape indices of the weights, one per input
 * @field b {int} tape index of the bias
 */
def struct Neuron {
    w as list of int,
    b as int
};

/**
 * A fully connected layer: a list of neurons over the same inputs, sharing one
 * activation.
 *
 * @field neurons {list of Neuron} the layer's neurons, in output order
 * @field act {Act} the nonlinearity applied to every neuron's sum
 */
def struct Layer {
    neurons as list of Neuron,
    act as Act
};

/**
 * A multi-layer perceptron: layers applied in order.
 *
 * @field layers {list of Layer} the layers, input side first
 */
def struct Mlp {
    layers as list of Layer
};

# --- construction: every call here appends parameter leaves to the tape --------

/**
 * Creates a neuron with `nin` weights, each a fresh leaf.
 *
 * Weights and the bias start uniform in `[-1, 1)`, as in micrograd. Seed with
 * `math.randSeed` first if the run needs to be reproducible.
 *
 * @param nin {int} how many inputs the neuron takes
 * @return {Neuron} a neuron whose parameters are the nodes just appended
 */
func neuronNew(nin as int) {
    def w as list of int init [];
    def k as int init 0;
    while ($k < $nin) {
        $w[] = leaf(math.rand() * 2.0 - 1.0);
        $k = $k + 1;
    }
    return Neuron{w: $w, b: leaf(math.rand() * 2.0 - 1.0)};
}

/**
 * Creates a layer of `nout` neurons, each taking `nin` inputs.
 *
 * @param nin {int} inputs per neuron
 * @param nout {int} how many neurons the layer has
 * @param act {Act} the nonlinearity every neuron in the layer applies
 * @return {Layer} the new layer
 */
func layerNew(nin as int, nout as int, act as Act) {
    def ns as list of Neuron init [];
    def k as int init 0;
    while ($k < $nout) {
        $ns[] = neuronNew($nin);
        $k = $k + 1;
    }
    return Layer{neurons: $ns, act: $act};
}

/**
 * Creates an all-tanh MLP.
 *
 * `mlpNew(3, [4, 4, 1])` is micrograd's first demo network: three inputs, two
 * hidden layers of four neurons, one output. Call this before building anything
 * else, so the parameters occupy the leading tape indices.
 *
 * @param nin {int} how many inputs the network takes
 * @param sizes {list of int} neuron count per layer, input side first
 * @return {Mlp} the new network
 */
func mlpNew(nin as int, sizes as list of int) {
    def ls as list of Layer init [];
    def prev as int init $nin;
    def k as int init 0;
    while ($k < len($sizes)) {
        $ls[] = layerNew($prev, $sizes[$k], Act.Tanh);
        $prev = $sizes[$k];
        $k = $k + 1;
    }
    return Mlp{layers: $ls};
}

/**
 * Creates a classifier MLP: relu hidden layers, a linear output layer.
 *
 * The shape micrograd's two-moons demo uses. The output layer is `Linear` on
 * purpose - the margin loss wants a score that can exceed 1 in either direction,
 * which a `Tanh` output could never produce.
 *
 * @param nin {int} how many inputs the network takes
 * @param sizes {list of int} neuron count per layer, input side first; the last
 *   entry is the output layer
 * @return {Mlp} the new network
 */
func mlpNewClassifier(nin as int, sizes as list of int) {
    def ls as list of Layer init [];
    def prev as int init $nin;
    def k as int init 0;
    while ($k < len($sizes)) {
        def a as Act init Act.Relu;
        if ($k == len($sizes) - 1) {
            $a = Act.Linear;
        }
        $ls[] = layerNew($prev, $sizes[$k], $a);
        $prev = $sizes[$k];
        $k = $k + 1;
    }
    return Mlp{layers: $ls};
}

# --- the forward pass: builds graph, returns tape indices ---------------------

/**
 * Runs one neuron over its inputs, without the activation.
 *
 * @param n {Neuron} the neuron
 * @param xs {list of int} tape indices of the inputs, one per weight
 * @return {int} tape index of `sum(w_i * x_i) + b`
 */
func neuronSum(n as Neuron, xs as list of int) {
    def s as int init $n.b;
    def k as int init 0;
    while ($k < len($n.w)) {
        $s = add($s, mul($n.w[$k], $xs[$k]));
        $k = $k + 1;
    }
    return $s;
}

/**
 * Runs one neuron over its inputs and applies an activation.
 *
 * @param n {Neuron} the neuron
 * @param xs {list of int} tape indices of the inputs, one per weight
 * @param act {Act} the nonlinearity to apply
 * @return {int} tape index of `act(sum(w_i * x_i) + b)`
 */
func neuronForwardAct(n as Neuron, xs as list of int, act as Act) {
    def s as int init neuronSum($n, $xs);
    match ($act) {
        when Tanh { return tanhOp($s); }
        when Relu { return reluOp($s); }
        when Linear { return $s; }
    }
    return $s;
}

/**
 * Runs one neuron with a tanh activation.
 *
 * Kept for the v3 demos, which predate layer activations.
 *
 * @param n {Neuron} the neuron
 * @param xs {list of int} tape indices of the inputs, one per weight
 * @return {int} tape index of `tanh(sum(w_i * x_i) + b)`
 */
func neuronForward(n as Neuron, xs as list of int) {
    return neuronForwardAct($n, $xs, Act.Tanh);
}

/**
 * Runs every neuron in a layer over the same inputs, applying the layer's
 * activation.
 *
 * @param l {Layer} the layer
 * @param xs {list of int} tape indices of the inputs
 * @return {list of int} tape indices of the layer's outputs
 */
func layerForward(l as Layer, xs as list of int) {
    def outs as list of int init [];
    def k as int init 0;
    while ($k < len($l.neurons)) {
        $outs[] = neuronForwardAct($l.neurons[$k], $xs, $l.act);
        $k = $k + 1;
    }
    return $outs;
}

/**
 * Runs the network: each layer's outputs are the next layer's inputs.
 *
 * @param m {Mlp} the network
 * @param xs {list of int} tape indices of the inputs
 * @return {list of int} tape indices of the final layer's outputs
 */
func mlpForward(m as Mlp, xs as list of int) {
    def cur as list of int init $xs;
    def k as int init 0;
    while ($k < len($m.layers)) {
        $cur = layerForward($m.layers[$k], $cur);
        $k = $k + 1;
    }
    return $cur;
}

# --- parameters ---------------------------------------------------------------

/**
 * Collects every parameter index in the network.
 *
 * Because construction appends nothing but parameters, the result is exactly
 * `0 .. len(result)`, in order - but collecting it explicitly keeps the training
 * loop honest about what it is updating, and mirrors micrograd's `parameters()`.
 *
 * @param m {Mlp} the network
 * @return {list of int} tape indices of every weight and bias
 */
func mlpParams(m as Mlp) {
    def ps as list of int init [];
    def li as int init 0;
    while ($li < len($m.layers)) {
        def l as Layer init $m.layers[$li];
        def ni as int init 0;
        while ($ni < len($l.neurons)) {
            def n as Neuron init $l.neurons[$ni];
            def wi as int init 0;
            while ($wi < len($n.w)) {
                $ps[] = $n.w[$wi];
                $wi = $wi + 1;
            }
            $ps[] = $n.b;
            $ni = $ni + 1;
        }
        $li = $li + 1;
    }
    return $ps;
}

/**
 * Takes one SGD step on every parameter of the network.
 *
 * @param ps {list of int} tape indices of the parameters
 * @param lr {float} the learning rate
 * @return {null}
 */
func sgdStep(ps as list of int, lr as float) {
    def k as int init 0;
    while ($k < len($ps)) {
        sgd($ps[$k], $lr);
        $k = $k + 1;
    }
}

/**
 * Takes one SGD step with L2 weight decay, without ever building the L2 graph.
 *
 * The regularizer `alpha * sum(p^2)` has the closed-form gradient `2*alpha*p` for
 * each parameter, so there is no reason to make the engine derive it: this adds
 * that term straight into each parameter's gradient with `accum`, then steps.
 *
 * Mathematically identical to v4's `add($dataLoss, mul(leaf(ALPHA), $reg))`, and
 * it was the single largest win in v5 - on the two-moons run the L2 graph was 210
 * of the 2313 nodes in every batch, all of them built, walked backward, and thrown
 * away to compute a number already known in closed form.
 *
 * @param ps {list of int} tape indices of the parameters
 * @param lr {float} the learning rate
 * @param alpha {float} the L2 regularization strength
 * @return {null}
 */
func sgdStepDecay(ps as list of int, lr as float, alpha as float) {
    def k as int init 0;
    while ($k < len($ps)) {
        accum($ps[$k], 2.0 * $alpha * valueOf($ps[$k]));
        sgd($ps[$k], $lr);
        $k = $k + 1;
    }
}
