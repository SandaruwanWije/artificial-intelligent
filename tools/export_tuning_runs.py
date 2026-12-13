"""Runs every training run the blog's tuning article shows, and writes their numbers.

    uv run python tools/export_tuning_runs.py <folder to write into>

It writes numbers.json: five runs with a different thing to fix in each (with
the chances each run gives a few real pictures after every epoch, and those
pictures), a
learning rate range test, a steady rate against warm up and decay, a grid
search against random searches, and the tuned digit reader. Every run uses
the library's own pieces on the MNIST pictures. It takes a few minutes.
"""

import base64
import json
import os
import sys
from random import Random

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neural_network.arrays import ArrayBackpropagation  # noqa: E402
from neural_network.batches import Batches, Shuffle  # noqa: E402
from neural_network.digits import BatchTrainer, DigitReader, MnistFile, SoftmaxCrossEntropy  # noqa: E402
from neural_network.gradient_descent import GradientDescent  # noqa: E402
from neural_network.training import Losses  # noqa: E402
from neural_network.tuning import (CurveReading, Dial, GridSearch, RandomSearch, RateRangeTest,  # noqa: E402
                                   ScheduledTrainer, Steady, WarmUpThenDecay)

np.seterr(all="ignore")
BACKPROPAGATION = ArrayBackpropagation(SoftmaxCrossEntropy())
BATCH, SEED = 32, 1
FILE = MnistFile(os.path.join(os.path.dirname(__file__), "..", "data", "mnist.npz"))
TRAINING, VALIDATION, TEST = FILE.training(), FILE.validation(), FILE.test()
# The pictures the article shows going through each run: a few of the training
# pile, and a few of the validation pile whose chances it shows after every epoch.
SHOWN_TRAINING, SHOWN_VALIDATION = 24, 8
# The steps inside the first epoch after which those chances are also read, to show how fast a run learns.
EARLY_STEPS = [5, 15, 40, 100, 250, 600]


def rounded(values) -> list[float]:
    return [round(float(value), 4) for value in values]


def shown(pictures, count: int) -> dict:
    """The first pictures of a pile, packed for the page: each pixel as one byte, and their labels."""
    pixels = np.round(pictures.inputs[:count] * 255).astype(np.uint8)
    return {"labels": [int(label) for label in pictures.labels[:count]], "pixels": base64.b64encode(pixels.tobytes()).decode()}


def curve(name: str, hidden: int, rate: float, epochs: int, pictures: int) -> dict:
    """One run with a steady rate: both losses after every epoch, what the library reads from them, and the
    chances it gives the shown validation pictures after every epoch. The loop is train_and_validate's own,
    so the losses are the same; reading the chances between epochs changes nothing in the training."""
    reader = DigitReader(hidden, Random(SEED))
    trainer = BatchTrainer(reader, BACKPROPAGATION, GradientDescent(rate))
    inputs, truths = TRAINING.inputs[:pictures], TRAINING.truths[:pictures]
    shuffle = Shuffle(Random(SEED + 100))
    losses = Losses([trainer.loss(inputs, truths)], [trainer.loss(VALIDATION.inputs, VALIDATION.truths)])
    chances = [reader.chances(VALIDATION.inputs[:SHOWN_VALIDATION])]
    early = []
    for epoch in range(epochs):
        if epoch == 0:
            # BatchTrainer.epoch, step by step, so the chances can be read part way through the first epoch
            batches = Batches(BATCH).cut(shuffle.shuffled(list(range(inputs.shape[0]))))
            for b in range(len(batches)):
                trainer.step(inputs[batches[b]], truths[batches[b]])
                if b + 1 in EARLY_STEPS:
                    early.append(reader.chances(VALIDATION.inputs[:SHOWN_VALIDATION]))
        else:
            trainer.epoch(inputs, truths, BATCH, shuffle)
        losses.training.append(trainer.loss(inputs, truths))
        losses.validation.append(trainer.loss(VALIDATION.inputs, VALIDATION.truths))
        chances.append(reader.chances(VALIDATION.inputs[:SHOWN_VALIDATION]))
    says = CurveReading(losses, good_enough=0.1).says()
    print(name, says, reader.right(VALIDATION), flush=True)
    return {"hidden": hidden, "rate": rate, "epochs": epochs, "pictures": pictures, "says": says,
            "training": rounded(losses.training), "validation": rounded(losses.validation), "right": reader.right(VALIDATION),
            "chances": [[[round(float(c), 3) for c in row] for row in after] for after in chances],
            "early": {"steps": EARLY_STEPS[:len(early)], "stepsPerEpoch": -(-inputs.shape[0] // BATCH),
                      "chances": [[[round(float(c), 3) for c in row] for row in after] for after in early]}}


def chances_of(reader) -> list:
    """The chances a reader gives the shown validation pictures, rounded for the page."""
    return [[round(float(c), 3) for c in row] for row in reader.chances(VALIDATION.inputs[:SHOWN_VALIDATION])]


def scheduled(hidden: int, schedule, epochs: int, keep: bool = False) -> dict:
    """One run on all the training pictures with a schedule: the validation loss after every epoch, and with
    `keep` the chances for the shown pictures after every epoch. The loop is train_and_validate's own."""
    reader = DigitReader(hidden, Random(SEED))
    trainer = ScheduledTrainer(reader, BACKPROPAGATION, schedule)
    shuffle = Shuffle(Random(SEED + 100))
    losses = Losses([trainer.loss(TRAINING.inputs, TRAINING.truths)], [trainer.loss(VALIDATION.inputs, VALIDATION.truths)])
    chances = [chances_of(reader)]
    for epoch in range(epochs):
        trainer.epoch(TRAINING.inputs, TRAINING.truths, BATCH, shuffle)
        losses.training.append(trainer.loss(TRAINING.inputs, TRAINING.truths))
        losses.validation.append(trainer.loss(VALIDATION.inputs, VALIDATION.truths))
        chances.append(chances_of(reader))
    print("scheduled", hidden, type(schedule).__name__, reader.right(VALIDATION), flush=True)
    found = {"validation": rounded(losses.validation), "training": rounded(losses.training),
             "right": reader.right(VALIDATION), "test": reader.right(TEST)}
    if keep:
        found["chances"] = chances
    return found


def trial(trial: dict) -> tuple[int, list]:
    """A short run for one trial of a search: 2 epochs on 10,000 pictures. The score is the validation pictures
    read right; the chances for the shown pictures come with it."""
    reader = DigitReader(round(trial["hidden_neurons"]), Random(SEED))
    trainer = BatchTrainer(reader, BACKPROPAGATION, GradientDescent(trial["learning_rate"]))
    shuffle = Shuffle(Random(SEED + 100))
    for epoch in range(2):
        trainer.epoch(TRAINING.inputs[:10000], TRAINING.truths[:10000], BATCH, shuffle)
    return reader.right(VALIDATION), chances_of(reader)


def searched(trials: list[dict], keep: bool = False) -> list[dict]:
    found = []
    for one in trials:
        right, chances = trial(one)
        row = {"learning_rate": round(one["learning_rate"], 4), "hidden_neurons": round(one["hidden_neurons"]), "right": right}
        if keep:
            row["chances"] = chances
        found.append(row)
    return found


def main(folder: str) -> None:
    numbers = {"curves": {
        "healthy": curve("healthy", 64, 0.1, 10, 50000),
        "too_high": curve("too high", 64, 2.0, 10, 50000),
        "too_low": curve("too low", 64, 0.001, 10, 50000),
        "underfit": curve("underfit", 2, 0.1, 10, 50000),
        "overfit": curve("overfit", 64, 0.1, 60, 500),
    }, "shown": {"training": shown(TRAINING, SHOWN_TRAINING), "validation": shown(VALIDATION, SHOWN_VALIDATION)}}

    # RateRangeTest.run, step by step, so the chances can be read every 25 steps as the rate climbs
    test = RateRangeTest(lowest=0.0001, highest=10.0, steps=300)
    reader = DigitReader(64, Random(SEED))
    trainer = ScheduledTrainer(reader, BACKPROPAGATION, test.schedule)
    batches = Batches(BATCH).cut(Shuffle(Random(SEED + 100)).shuffled(list(range(TRAINING.inputs.shape[0]))))
    seen = []
    for step in range(test.steps):
        rows = batches[step]
        test.losses.append(trainer.loss(TRAINING.inputs[rows], TRAINING.truths[rows]))
        test.rates.append(test.schedule.rate(step))
        trainer.step(TRAINING.inputs[rows], TRAINING.truths[rows])
        if (step + 1) % 25 == 0:
            seen.append({"step": step + 1, "rate": float(f"{test.rates[-1]:.4g}"), "chances": chances_of(reader)})
    smoothed = test.smoothed()
    numbers["range"] = {"rates": [float(f"{rate:.4g}") for rate in test.rates], "losses": rounded(test.losses),
                        "smoothed": rounded(smoothed), "lowest": round(test.rates[smoothed.index(min(smoothed))], 4),
                        "suggested": round(test.suggested_rate(), 4), "seen": seen}

    steps = 10 * 1563
    numbers["schedules"] = {"steady": scheduled(64, Steady(0.3), 10, keep=True),
                            "warm": scheduled(64, WarmUpThenDecay(peak=0.3, warm_up_steps=500, total_steps=steps), 10, keep=True),
                            "peak": 0.3, "warm_up_steps": 500, "total_steps": steps}

    dials = [Dial("learning_rate", 0.001, 1.0), Dial("hidden_neurons", 16, 256)]
    grid = searched(GridSearch(dials, values_per_dial=3).trials(), keep=True)
    best_of_grid = max(trial["right"] for trial in grid)
    by_seed = []
    for seed in range(1, 13):
        trials = searched(RandomSearch(dials, count=9, random=Random(seed)).trials(), keep=seed == 1)
        by_seed.append({"seed": seed, "best": max(trial["right"] for trial in trials), "trials": trials})
        print("random search", seed, by_seed[-1]["best"], "grid", best_of_grid, flush=True)
    numbers["search"] = {"grid": grid, "gridBest": best_of_grid, "random": by_seed[0]["trials"], "randomBest": by_seed[0]["best"],
                         "bestBySeed": [run["best"] for run in by_seed],
                         "randomWins": sum(1 for run in by_seed if run["best"] > best_of_grid)}

    # The tuned reader: more neurons, a higher rate, a little longer. Chosen on the validation pile, tested once.
    steps = 12 * 1563
    steady = scheduled(256, Steady(0.3), 12, keep=True)
    warm = scheduled(256, WarmUpThenDecay(peak=0.3, warm_up_steps=500, total_steps=steps), 12)
    numbers["tuned"] = {"hidden": 256, "rate": 0.3, "epochs": 12, "steady": steady, "warm": warm,
                        "before": {"hidden": 64, "rate": 0.1, "epochs": 10, "right": 9743, "test": 9774}}
    with open(os.path.join(folder, "numbers.json"), "w", encoding="utf-8") as out:
        json.dump(numbers, out)
        out.write("\n")
    print("written", flush=True)


main(sys.argv[1])
