"""Printing for the digit reader's program: the reader top to bottom, a training table, one neuron, one picture, a score."""

import numpy as np

from neural_network.arrays.report import Report
from neural_network.digits.confusion import Confusion
from neural_network.digits.drawing import Drawing
from neural_network.digits.pictures import DigitPictures
from neural_network.digits.reader import DigitReader

# In the training table, one # stands for this many pictures read wrong, and the bar is cut off at this width.
PICTURES_PER_MARK = 25
WIDEST_BAR = 30


class DigitReport(Report):
    """Prints a digit reader so it can be looked at: what it holds, how it learns, and what it does with a picture."""

    def __init__(self, reader: DigitReader):
        self.reader = reader
        self.drawing = Drawing()

    def top_to_bottom(self) -> None:
        """The reader as the path a picture takes through it, with the numbers each layer holds."""
        hidden, scores = self.reader.layers
        pixels, neurons = hidden.weights.shape
        digits = scores.weights.shape[1]
        in_hidden = hidden.weights.size + hidden.biases.size
        in_scores = scores.weights.size + scores.biases.size
        print(f"\n  a picture      28 x 28 = {pixels} pixels, each from 0 (paper) to 1 (ink)")
        print("      |")
        print(f"  layer 1        {neurons} neurons. Each one reads all {pixels} pixels.")
        print(f"      |          {neurons} x {pixels} weights + {neurons} biases = {in_hidden:,} numbers")
        print(f"  layer 2        {digits} neurons, one for each digit. Each one reads the {neurons} outputs of layer 1.")
        print(f"      |          {digits} x {neurons} weights + {digits} biases = {in_scores:,} numbers")
        print(f"  {digits} chances     one for each digit, and together they add up to 1")
        print("      |")
        print("  the answer     the digit with the largest chance")
        print(f"\n  {in_hidden + in_scores:,} numbers in all, and training set every one of them.")
        print("  To look inside one neuron of layer 1:  show 12")

    def training_heading(self, pictures: int) -> None:
        print(f"\n  After each epoch the reader is tested on {pictures:,} pictures that it never trains on.")
        print(f"\n  epoch   loss     read right   read wrong   (each # is {PICTURES_PER_MARK} pictures read wrong)")

    def training_line(self, epoch: int, loss: float, validation: DigitPictures) -> None:
        """One line of the training table: the loss, the unseen pictures read right, and a bar of the ones read wrong."""
        right = self.reader.right(validation)
        pictures = validation.inputs.shape[0]
        marks = round((pictures - right) / PICTURES_PER_MARK)
        bar = "#" * marks
        if marks > WIDEST_BAR:
            bar = "#" * WIDEST_BAR + "..."
        print(f"  {epoch:>5}   {loss:.4f}   {100 * right / pictures:>9.1f}%   {pictures - right:>10,}   {bar}", flush=True)

    def neuron(self, n: int) -> None:
        """One hidden neuron: where ink pushes it on, where ink pushes it off, and what it then says about each digit."""
        hidden, scores = self.reader.layers
        print("\n  It holds one weight for each of the 784 pixels. Here they are, laid out like the picture it reads:")
        print("    #  ink here pushes the neuron on")
        print("    -  ink here pushes it off")
        print("       blank: ink here hardly matters\n")
        self.drawing.weights(hidden.weights[:, n])
        added = scores.weights[n]
        print("\n  When it is on, it raises or lowers the score of each digit:")
        for digit in range(10):
            bar = ("+" if added[digit] > 0 else "-") * round(abs(added[digit]) * 10)
            print(f"    {digit}  {added[digit]:+.2f}  {bar}")
        print(f"\n  So it speaks most for {int(added.argmax())} and most against {int(added.argmin())}.")

    def reading(self, pixels: np.ndarray, label: int) -> None:
        """One picture, the chance the reader gives each digit, and whether it read the picture right."""
        print()
        self.drawing.picture(pixels)
        inputs = pixels.reshape(1, 784)
        chances = self.reader.chances(inputs)[0]
        print("\n  The chance the reader gives each digit:")
        for digit in range(10):
            bar = "#" * round(chances[digit] * 30)
            print(f"    {digit}   {chances[digit]:.2f}  {bar}")
        read = int(self.reader.digits(inputs)[0])
        verdict = "Right." if read == label else "Wrong."
        print(f"\n  The largest chance is for {read}, so the reader says {read}. The picture shows a {label}. {verdict}")

    def checked(self, labels: np.ndarray, digits_read: np.ndarray) -> None:
        """The score, then a line for each digit: how many of its pictures were read right, and what it was taken for."""
        confusion = Confusion(labels, digits_read)
        pictures = int(confusion.counts.sum())
        right = confusion.right()
        print(f"\n  read right   {right:>6,} of {pictures:,}   {100 * right / pictures:.1f}%")
        print(f"  read wrong   {pictures - right:>6,}")
        print("\n  digit   pictures   read right            most often taken for")
        for digit in range(10):
            row = confusion.counts[digit].copy()
            shown = int(row.sum())
            row[digit] = 0
            taken_for = int(row.argmax())
            print(f"  {digit:>5}   {shown:>8,}   {confusion.counts[digit, digit]:>6,}   "
                  f"{100 * confusion.counts[digit, digit] / shown:>5.1f}%      {taken_for}   ({row[taken_for]} times)")
        true_digit, digit_read, count = confusion.worst_mix_up()
        print(f"\n  The mix up that happened most: the digit {true_digit} read as {digit_read}, {count} times.")
        # Picture numbers start at 1, as in "run 9".
        wrong_pictures = (np.nonzero(digits_read != labels)[0] + 1).tolist()
        first = ", ".join(str(number) for number in wrong_pictures[:6])
        print(f"  The first pictures it read wrong: {first}. To look at one:  run {wrong_pictures[0]}")
