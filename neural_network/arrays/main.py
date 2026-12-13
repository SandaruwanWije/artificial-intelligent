"""The mango network as a program: train it on the crate, then ask it about a mango.

Run it from the top folder of the repo:

    uv run python -m neural_network.arrays.main                train, then run
    uv run python -m neural_network.arrays.main train          learn from data/mangoes.csv and save the network
    uv run python -m neural_network.arrays.main run            every mango of the crate, checked against the truth
    uv run python -m neural_network.arrays.main run 0.9 0.8    one mango of your own, worked through every neuron
"""

import csv
import os
import sys
import time

import numpy as np

from neural_network.activations import RELU, SIGMOID
from neural_network.arrays import (ARRAY_RELU, ARRAY_SIGMOID, ArrayBackpropagation, ArrayCrossEntropy,
                                   ArrayLayer, ArrayNetwork, ArrayTrainer, ExampleArrays)
from neural_network.arrays.report import NetworkReport
from neural_network.arrays.saved import SavedNetwork
from neural_network.batches import Batches
from neural_network.gradient_descent import GradientDescent
from neural_network.network import Layer
from neural_network.neuron import Neuron

DATA = os.path.join(os.path.dirname(__file__), "data")
MANGOES = os.path.join(DATA, "mangoes.csv")
TRAINED = os.path.join(DATA, "trained.npz")
LEARNING_RATE = 0.5
# The crate is cut into batches of 6 mangoes. Each batch gives one step, so an epoch is 6 steps.
BATCH_SIZE = 6
EPOCHS = 200
SHOW_EVERY = 25
# Training takes a blink. This wait after each line of the table lets you watch the loss fall. 0 turns it off.
PAUSE = 1.0


def crate(mangoes_file: str = MANGOES) -> ExampleArrays:
    """The mangoes of data/mangoes.csv: inputs (yellow, soft) and truths (ripe, sour), a row for each mango."""
    examples = []
    with open(mangoes_file, newline="") as file:
        for row in csv.DictReader(file):
            inputs = [float(row["yellow"]), float(row["soft"])]
            truths = [float(row["ripe"]), float(row["sour"])]
            examples.append((inputs, truths))
    return ExampleArrays(examples)


def new_network() -> ArrayNetwork:
    """The network before any training: 2 inputs, 3 ReLU neurons, then 2 sigmoid answers, "ripe?" and "sour?"."""
    hidden = Layer([Neuron([0.8, -0.4], 0.1, RELU), Neuron([0.3, 0.9], -0.2, RELU), Neuron([-0.6, 0.5], 0.3, RELU)])
    output = Layer([Neuron([1.2, -0.7, 0.5], -0.1, SIGMOID), Neuron([0.6, 0.4, -0.3], -0.2, SIGMOID)])
    return ArrayNetwork([ArrayLayer(hidden, ARRAY_RELU), ArrayLayer(output, ARRAY_SIGMOID)])


def saved_network() -> ArrayNetwork:
    """The network with the numbers the last training left in data/trained.npz."""
    saved = SavedNetwork(TRAINED)
    if not saved.exists():
        sys.exit("There is no trained network yet. Train one first: uv run python -m neural_network.arrays.main train")
    network = new_network()
    saved.load_into(network)
    return network


def report_of(network: ArrayNetwork) -> NetworkReport:
    return NetworkReport(network, ["yellow", "soft"], ["ripe?", "sour?"])


def train() -> None:
    """Starts from the new network. Each epoch takes one step downhill for every batch. Saves what it learned."""
    mangoes = crate()
    network = new_network()
    trainer = ArrayTrainer(network, ArrayBackpropagation(ArrayCrossEntropy()), GradientDescent(LEARNING_RATE))
    report = report_of(network)
    report.settings(mangoes.inputs.shape[0], "mangoes", BATCH_SIZE, EPOCHS, LEARNING_RATE)
    # The row numbers of each batch: mangoes 1 to 6, then 7 to 12, and so on.
    row_numbers = list(range(mangoes.inputs.shape[0]))
    batches = Batches(BATCH_SIZE).cut(row_numbers)
    report.training_heading()
    first_loss = trainer.loss(mangoes.inputs, mangoes.truths)
    report.training_line(0, first_loss, first_loss, network.answer(mangoes.inputs), mangoes.truths)
    for epoch in range(1, EPOCHS + 1):
        for rows in batches:
            trainer.step(mangoes.inputs[rows], mangoes.truths[rows])
        if epoch % SHOW_EVERY == 0:
            time.sleep(PAUSE)
            loss = trainer.loss(mangoes.inputs, mangoes.truths)
            report.training_line(epoch, loss, first_loss, network.answer(mangoes.inputs), mangoes.truths)
    SavedNetwork(TRAINED).save(network)
    print(f"\n  Saved in {os.path.relpath(TRAINED)}")


def run(numbers: list[str]) -> None:
    """With two numbers, one mango goes through the network step by step. With none, the whole crate does."""
    network = saved_network()
    report = report_of(network)
    if len(numbers) == 2:
        mango = np.array([[float(numbers[0]), float(numbers[1])]])
        print(f"\nRUN  One mango goes through the trained network: yellow {mango[0][0]:.2f}, soft {mango[0][1]:.2f}")
        report.one(mango)
    else:
        mangoes = crate()
        print(f"\nRUN  Each of the {mangoes.inputs.shape[0]} mangoes in the crate goes through the trained network.")
        print("     Its two answers are checked against the truth in data/mangoes.csv.")
        report.checked(mangoes.inputs, network.answer(mangoes.inputs), mangoes.truths)


def main(arguments: list[str]) -> None:
    command = arguments[0] if arguments else "all"
    if command not in ("train", "run", "all"):
        sys.exit(__doc__)
    if command in ("train", "all"):
        train()
    if command in ("run", "all"):
        run(arguments[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
