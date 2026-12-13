"""The mango network in PyTorch and in Keras, as a program: train it on the crate, then ask it about a mango.

Run it from the top folder of the repo. The first word picks the library, torch or keras:

    uv run python -m neural_network.libraries.main                      everything, with PyTorch and then Keras
    uv run python -m neural_network.libraries.main torch                train, then run, with PyTorch
    uv run python -m neural_network.libraries.main torch train          learn from data/mangoes.csv and save the network
    uv run python -m neural_network.libraries.main keras run            every mango of the crate, checked against the truth
    uv run python -m neural_network.libraries.main keras run 0.9 0.8    one mango of your own: how yellow, how soft
"""

import os
import sys
import time

import numpy as np

from neural_network.arrays.main import crate
from neural_network.arrays.report import AnswersReport
from neural_network.libraries.programs import LEARNING_RATE, KerasProgram, LibraryProgram, TorchProgram

DATA = os.path.join(os.path.dirname(__file__), "data")
MANGOES = os.path.join(DATA, "mangoes.csv")
# The folder the trained networks are saved in.
SAVED = DATA
LIBRARIES = {"torch": TorchProgram, "keras": KerasProgram}
# The crate is cut into batches of 6 mangoes. Each batch gives one step, so an epoch is 6 steps.
BATCH_SIZE = 6
EPOCHS = 200
SHOW_EVERY = 25
# Training takes a blink. This wait after each line of the table lets you watch the loss fall. 0 turns it off.
PAUSE = 1.0


REPORT = AnswersReport(["yellow", "soft"], ["ripe?", "sour?"])


def trained(library: str) -> LibraryProgram:
    """The library's network with the numbers its last training saved."""
    program = LIBRARIES[library](SAVED)
    if not os.path.exists(program.file):
        sys.exit("There is no trained network yet. Train one first: "
                 f"uv run python -m neural_network.libraries.main {library} train")
    program.load()
    return program


def train(library: str) -> None:
    """Starts from the usual numbers. Each epoch takes one step downhill for every batch. Saves what it learned."""
    mangoes = crate(MANGOES)
    program = LIBRARIES[library](SAVED)
    REPORT.settings(mangoes.inputs.shape[0], "mangoes", BATCH_SIZE, EPOCHS, LEARNING_RATE,
                    f"\nTRAIN with {program.name}")
    REPORT.training_heading()
    first_loss = program.loss(mangoes.inputs, mangoes.truths)
    REPORT.training_line(0, first_loss, first_loss, program.answers(mangoes.inputs), mangoes.truths)
    for epoch in range(SHOW_EVERY, EPOCHS + 1, SHOW_EVERY):
        time.sleep(PAUSE)
        program.train(mangoes.inputs, mangoes.truths, SHOW_EVERY, BATCH_SIZE)
        loss = program.loss(mangoes.inputs, mangoes.truths)
        REPORT.training_line(epoch, loss, first_loss, program.answers(mangoes.inputs), mangoes.truths)
    program.save()
    print(f"\n  Saved in {os.path.relpath(program.file)}")


def run(library: str, numbers: list[str]) -> None:
    """With two numbers, the trained network answers for that one mango. With none, for the whole crate."""
    program = trained(library)
    if len(numbers) == 2:
        mango = np.array([[float(numbers[0]), float(numbers[1])]])
        print(f"\nRUN  One mango goes through the network {program.name} trained: "
              f"yellow {mango[0][0]:.2f}, soft {mango[0][1]:.2f}")
        REPORT.verdicts(program.answers(mango)[0])
    else:
        mangoes = crate(MANGOES)
        print(f"\nRUN  Each of the {mangoes.inputs.shape[0]} mangoes in the crate goes through the network {program.name} trained.")
        print("     Its two answers are checked against the truth in data/mangoes.csv.")
        REPORT.checked(mangoes.inputs, program.answers(mangoes.inputs), mangoes.truths)


def one_library(library: str, arguments: list[str]) -> None:
    command = arguments[0] if arguments else "all"
    if command not in ("train", "run", "all"):
        sys.exit(__doc__)
    if command in ("train", "all"):
        train(library)
    if command in ("run", "all"):
        run(library, arguments[1:])


def main(arguments: list[str]) -> None:
    if not arguments:
        one_library("torch", [])
        one_library("keras", [])
    elif arguments[0] in LIBRARIES:
        one_library(arguments[0], arguments[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
