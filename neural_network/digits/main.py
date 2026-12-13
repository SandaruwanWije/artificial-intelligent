"""The digit reader as a program: train it on the MNIST pictures, look inside it, and have it read a picture.

Run it from the top folder of the repo:

    uv run python -m neural_network.digits.main            train, then show, then run
    uv run python -m neural_network.digits.main train      learn from the 50,000 training pictures and save the reader
    uv run python -m neural_network.digits.main show       the saved reader from top to bottom, and the numbers each layer holds
    uv run python -m neural_network.digits.main show 12    hidden neuron 12 of 64: its 784 weights, drawn like a picture
    uv run python -m neural_network.digits.main run        the 10,000 test pictures, checked against the truth, digit by digit
    uv run python -m neural_network.digits.main run 7      test picture 7 of 10,000, and the chance it gives each digit
"""

import os
import sys
import time
from random import Random

from neural_network.arrays import ArrayBackpropagation
from neural_network.arrays.saved import SavedNetwork
from neural_network.batches import Shuffle
from neural_network.digits import BatchTrainer, DigitReader, MnistFile, SoftmaxCrossEntropy
from neural_network.digits.report import DigitReport
from neural_network.gradient_descent import GradientDescent

HERE = os.path.dirname(__file__)
# The pictures are about 11 MB and are shared with other ideas, so they sit in the repo's own data folder.
MNIST = os.path.join(HERE, "..", "..", "data", "mnist.npz")
TRAINED = os.path.join(HERE, "data", "trained.npz")
HIDDEN_NEURONS = 64
LEARNING_RATE = 0.1
BATCH_SIZE = 32
EPOCHS = 10
SEED = 1
# An epoch takes about a second. This wait after each line of the table lets you watch the loss fall. 0 turns it off.
PAUSE = 1.0


def pictures() -> MnistFile:
    """The MNIST file. The first time, it is fetched from the address in MnistFile."""
    file = MnistFile(MNIST)
    if not os.path.exists(MNIST):
        print(f"Fetching the MNIST pictures, about 11 MB, into {os.path.relpath(MNIST)}")
        file.download()
    return file


def new_reader() -> DigitReader:
    """The reader before any training: 784 inputs, 64 ReLU neurons, 10 scores, with random starting weights."""
    return DigitReader(HIDDEN_NEURONS, Random(SEED))


def saved_reader() -> DigitReader:
    """The reader with the numbers the last training left in data/trained.npz."""
    saved = SavedNetwork(TRAINED)
    if not saved.exists():
        sys.exit("There is no trained reader yet. Train one first: uv run python -m neural_network.digits.main train")
    reader = new_reader()
    saved.load_into(reader)
    return reader


def train() -> None:
    """Ten trips through the training pictures in batches of 32. After each, the validation pictures are read."""
    file = pictures()
    training = file.training()
    validation = file.validation()
    reader = new_reader()
    trainer = BatchTrainer(reader, ArrayBackpropagation(SoftmaxCrossEntropy()), GradientDescent(LEARNING_RATE))
    shuffle = Shuffle(Random(SEED + 100))
    report = DigitReport(reader)
    report.settings(training.inputs.shape[0], "pictures", BATCH_SIZE, EPOCHS, LEARNING_RATE)
    report.training_heading(validation.inputs.shape[0])
    report.training_line(0, trainer.loss(training.inputs, training.truths), validation)
    for epoch in range(1, EPOCHS + 1):
        time.sleep(PAUSE)
        trainer.epoch(training.inputs, training.truths, BATCH_SIZE, shuffle)
        report.training_line(epoch, trainer.loss(training.inputs, training.truths), validation)
    SavedNetwork(TRAINED).save(reader)
    print(f"\n  Saved in {os.path.relpath(TRAINED)}")


def show(numbers: list[str]) -> None:
    """With a number, one hidden neuron of the trained reader. With none, the reader from top to bottom."""
    if len(numbers) == 1:
        print(f"\nSHOW  Hidden neuron {numbers[0]} of {HIDDEN_NEURONS} in the trained reader")
        DigitReport(saved_reader()).neuron(int(numbers[0]) - 1)
    else:
        print("\nSHOW  The trained reader. A picture goes in at the top, and a digit comes out at the bottom.")
        DigitReport(saved_reader()).top_to_bottom()


def run(numbers: list[str]) -> None:
    """With a number, the reader reads that one test picture. With none, all 10,000 of them."""
    reader = saved_reader()
    test = pictures().test()
    report = DigitReport(reader)
    if len(numbers) == 1:
        print(f"\nRUN  Test picture {numbers[0]} of {test.inputs.shape[0]:,} goes through the trained reader.")
        picture = int(numbers[0]) - 1
        report.reading(test.inputs[picture], int(test.labels[picture]))
    else:
        print(f"\nRUN  Each of the {test.inputs.shape[0]:,} test pictures goes through the trained reader.")
        print("     It never saw them in training. What it reads is checked against the digit each one shows.")
        report.checked(test.labels, reader.digits(test.inputs))


def main(arguments: list[str]) -> None:
    command = arguments[0] if arguments else "all"
    if command not in ("train", "show", "run", "all"):
        sys.exit(__doc__)
    if command in ("train", "all"):
        train()
    if command in ("show", "all"):
        show(arguments[1:])
    if command in ("run", "all"):
        run(arguments[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
