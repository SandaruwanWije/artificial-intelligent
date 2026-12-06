"""Backpropagation: the slope of the loss for every weight and bias, in one sweep backwards."""

from dataclasses import dataclass

from neural_network.dropout import NO_DROPOUT, Dropout
from neural_network.forward_pass import BatchForwardPass, LayerStep
from neural_network.loss import Loss
from neural_network.network import Layer, Network


@dataclass
class NeuronSlopes:
    """How the loss moves when each of one neuron's weights, or its bias, moves a little."""

    weights: list[float]
    bias: float


class Backpropagation:
    """Starts at the loss and walks back through the layers, sharing out the blame."""

    def __init__(self, loss: Loss, dropout: Dropout = NO_DROPOUT):
        self.loss = loss
        self.dropout = dropout

    def slopes(self, network: Network, inputs: list[float], truths: list[float]) -> list[list[NeuronSlopes]]:
        """One list per layer, one NeuronSlopes per neuron, in the same order as the network."""
        batch_of_one = [(inputs, truths)]
        return self.slopes_for_each(network, batch_of_one)[0]

    def slopes_for_each(self, network: Network,
                        batch: list[tuple[list[float], list[float]]]) -> list[list[list[NeuronSlopes]]]:
        """The slopes for every example of a batch. All of them go forward, then back, one layer at a time."""
        batch_inputs = []
        for inputs, truths in batch:
            batch_inputs.append(inputs)
        forward = BatchForwardPass(network, batch_inputs, self.dropout)
        blame_on_outputs = self.blame_on_answers(forward, batch)
        slopes = []
        for e in range(len(batch)):
            slopes.append([])
        layer_number = len(network.layers) - 1
        while layer_number >= 0:
            layer = network.layers[layer_number]
            steps = forward.steps_at(layer_number)
            layer_slopes, blame_on_inputs = self.back_through(layer, steps, blame_on_outputs)
            for e in range(len(batch)):
                slopes[e].insert(0, layer_slopes[e])
            # This layer's inputs are the outputs of the layer before it.
            blame_on_outputs = blame_on_inputs
            layer_number = layer_number - 1
        return slopes

    def blame_on_answers(self, forward: BatchForwardPass,
                         batch: list[tuple[list[float], list[float]]]) -> list[list[float]]:
        """Where the blame starts. For each example: how the loss moves when each of its answers moves."""
        blame_on_answers = []
        for e in range(len(batch)):
            answers = forward.passes[e].answer
            inputs, truths = batch[e]
            blame = []
            for i in range(len(truths)):
                blame.append(self.loss.slope(answers[i], truths[i]))
            blame_on_answers.append(blame)
        return blame_on_answers

    def back_through(self, layer: Layer, steps: list[LayerStep],
                     blame_on_outputs: list[list[float]]) -> tuple[list[list[NeuronSlopes]], list[list[float]]]:
        """One layer back, for every example. Returns the layer's slopes and the blame on its inputs."""
        layer_slopes = []
        batch_inputs = []
        batch_blame_at_totals = []
        for e in range(len(steps)):
            blame_at_totals = self.blame_at_totals(layer, steps[e], blame_on_outputs[e])
            layer_slopes.append(self.neuron_slopes(layer, steps[e], blame_at_totals))
            batch_inputs.append(steps[e].inputs)
            batch_blame_at_totals.append(blame_at_totals)
        # The layer may look at every example's blame before any of it goes back to the inputs.
        layer.see_blame(batch_inputs, batch_blame_at_totals)
        blame_on_inputs = []
        for e in range(len(steps)):
            blame_on_inputs.append(layer.blame_on_inputs(batch_inputs[e], batch_blame_at_totals[e]))
        return layer_slopes, blame_on_inputs

    def blame_at_totals(self, layer: Layer, step: LayerStep, blame_on_outputs: list[float]) -> list[float]:
        """Takes the blame on each neuron's output back through its activation, to its total."""
        blame_at_totals = []
        for n in range(len(layer.neurons)):
            # A neuron that dropout switched off passes no blame back.
            through_switch = blame_on_outputs[n] * step.switches[n]
            activation_slope = layer.neurons[n].activation.slope(step.totals[n])
            blame_at_totals.append(through_switch * activation_slope)
        return blame_at_totals

    def neuron_slopes(self, layer: Layer, step: LayerStep, blame_at_totals: list[float]) -> list[NeuronSlopes]:
        """A weight's slope is the blame at its neuron's total times its input. A bias's slope is that blame."""
        neuron_slopes = []
        for n in range(len(layer.neurons)):
            blame_at_total = blame_at_totals[n]
            weight_slopes = []
            for weight_input in layer.inputs_of(n, step.inputs):
                weight_slopes.append(blame_at_total * weight_input)
            bias_slope = blame_at_total
            neuron_slopes.append(NeuronSlopes(weight_slopes, bias_slope))
        return neuron_slopes
