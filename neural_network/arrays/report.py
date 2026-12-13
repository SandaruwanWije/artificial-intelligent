"""Printing for the programs: the settings of a run, a training table, checked answers, and one example worked out."""

import math

import numpy as np

from neural_network.arrays.forward_pass import ArrayForwardPass
from neural_network.arrays.network import ArrayNetwork

# How many characters wide the loss bar is before training.
BAR = 20


class Report:
    """What every program prints the same way: the settings of a training run."""

    def settings(self, examples: int, what: str, batch_size: int, epochs: int, learning_rate: float,
                 title: str = "TRAIN") -> None:
        """The run in five lines. A batch is the examples one step looks at, so an epoch has one step for each batch."""
        batches = math.ceil(examples / batch_size)
        whole = "   (all of them at once)" if batch_size == examples else ""
        steps = "step" if batches == 1 else "steps"
        print(f"{title}\n")
        print(f"  {what:<19}{examples:>7,}")
        print(f"  {'batch size':<19}{batch_size:>7,}{whole}")
        print(f"  {'batches per epoch':<19}{batches:>7,}   (so {batches:,} {steps} in each epoch)")
        print(f"  {'epochs':<19}{epochs:>7,}")
        print(f"  {'learning rate':<19}{learning_rate:>7}")


class AnswersReport(Report):
    """Prints what a network answers, whatever built it: a training table, one example's answers, a checked crate."""

    def __init__(self, input_names: list[str], answer_names: list[str]):
        self.input_names = input_names
        self.answer_names = answer_names

    def training_heading(self) -> None:
        line = f"\n  epoch   loss    {'':<{BAR}}"
        for name in self.answer_names:
            line = line + f"   {name + ' right':>12}"
        print(line)

    def training_line(self, epoch: int, loss: float, first_loss: float, answers: np.ndarray,
                      truths: np.ndarray) -> None:
        """One line of the training table: the loss, drawn as a bar that shrinks, and how many answers are right."""
        right = ((answers > 0.5) == (truths == 1)).sum(axis=0)
        bar = "#" * round(BAR * loss / first_loss)
        line = f"  {epoch:>5}   {loss:.4f}  {bar:<{BAR}}"
        for a in range(len(self.answer_names)):
            line = line + f"   {str(right[a]) + ' of ' + str(answers.shape[0]):>12}"
        print(line, flush=True)

    def verdicts(self, answers: np.ndarray) -> None:
        """One example's answers in words: yes when an answer is above a half."""
        print()
        for a in range(len(self.answer_names)):
            verdict = "yes" if answers[a] > 0.5 else "no"
            print(f"  {self.answer_names[a]}  {verdict:<3}  ({answers[a]:.2f})")

    def checked(self, inputs: np.ndarray, answers: np.ndarray, truths: np.ndarray) -> None:
        """A score for each question, then a table of only the wrong answers."""
        says_yes = answers > 0.5
        examples = inputs.shape[0]
        right = (says_yes == (truths == 1)).sum(axis=0)
        print(f"\n  {'question':<10}{'right':>10}{'wrong':>8}")
        for a in range(len(self.answer_names)):
            print(f"  {self.answer_names[a]:<10}{str(right[a]) + ' of ' + str(examples):>10}{examples - right[a]:>8}")
        print("\n  Every wrong answer. An answer is a number from 0 to 1: above 0.50 the network says yes.\n")
        heading = f"  {'mango':>5}"
        for name in self.input_names:
            heading = heading + f"{name:>9}"
        print(heading + f"   {'question':<10}{'it said':<12}truth")
        for example in range(examples):
            for a in range(len(self.answer_names)):
                if says_yes[example][a] != (truths[example][a] == 1):
                    line = f"  {example + 1:>5}"
                    for i in range(len(self.input_names)):
                        line = line + f"{inputs[example][i]:>9.2f}"
                    said = "yes" if says_yes[example][a] else "no"
                    truth = "yes" if truths[example][a] == 1 else "no"
                    print(line + f"   {self.answer_names[a]:<10}{said:<4}({answers[example][a]:.2f})  {truth}")


class NetworkReport(AnswersReport):
    """Also prints an array network the way it is worked out by hand: every neuron as one sum, with its numbers in place."""

    def __init__(self, network: ArrayNetwork, input_names: list[str], answer_names: list[str]):
        super().__init__(input_names, answer_names)
        self.network = network

    def names_of(self, layer_number: int) -> list[str]:
        """The last layer's neurons are the answers. The neurons of any other layer are numbered."""
        if layer_number == len(self.network.layers) - 1:
            return self.answer_names
        names = []
        for n in range(self.network.layers[layer_number].biases.shape[0]):
            names.append(f"neuron {n + 1}")
        return names

    def curve_of(self, layer_number: int) -> str:
        return type(self.network.layers[layer_number].activation).__name__.replace("Array", "")

    def sum_of(self, weights: np.ndarray, bias: float, reads: list[str]) -> str:
        """One neuron's sum, written out: each weight times what it reads, then the bias."""
        line = ""
        for i in range(len(reads)):
            sign = "-" if weights[i] < 0 else "+"
            if i == 0 and weights[i] >= 0:
                sign = " "
            line = line + f" {sign} {abs(weights[i]):.2f} x {reads[i]}"
        sign = "-" if bias < 0 else "+"
        return line + f" {sign} {abs(bias):.2f}"

    def one(self, inputs: np.ndarray) -> None:
        """One example worked through the network: every neuron's sum with the real numbers, and what came out."""
        forward = ArrayForwardPass(self.network, inputs)
        for layer_number in range(len(forward.steps)):
            layer = self.network.layers[layer_number]
            step = forward.steps[layer_number]
            names = self.names_of(layer_number)
            curve = self.curve_of(layer_number)
            print(f"\n  Layer {layer_number + 1}")
            reads = []
            for value in step.inputs[0]:
                reads.append(f"{value:.2f}")
            for n in range(len(names)):
                print(f"    {names[n]:<8} ={self.sum_of(layer.weights[:, n], layer.biases[n], reads)}"
                      f" = {step.totals[0][n]:>6.2f}   {curve} -> {step.outputs[0][n]:.2f}")
        print("\n  (Shown to two places. The program keeps every digit.)")
        self.verdicts(forward.answer[0])
