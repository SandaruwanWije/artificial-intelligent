"""Drawings in plain characters: a picture of a digit, and a neuron's weights laid out like one."""

import numpy as np

# From paper to ink, in five steps.
SHADES = " .+*#"
# A weight is drawn when it is at least this share of the neuron's largest weight.
WORTH_DRAWING = 0.25
SIDE = 28


class Drawing:
    """Draws 784 numbers as 28 lines inside a frame. Each pixel is two characters wide, so the drawing is square."""

    def framed(self, marks: list[str]) -> None:
        """Prints one two-character mark for each pixel, 28 to a line, with a frame around them."""
        edge = "    +" + "-" * (2 * SIDE) + "+"
        print(edge)
        for row in range(SIDE):
            print("    |" + "".join(marks[row * SIDE:(row + 1) * SIDE]) + "|")
        print(edge)

    def picture(self, pixels: np.ndarray) -> None:
        """A picture: each pixel is a number from 0 (paper) to 1 (ink), drawn darker the more ink it holds."""
        marks = []
        for pixel in pixels:
            shade = SHADES[round(pixel * 4)]
            marks.append(shade + shade)
        self.framed(marks)

    def weights(self, weights: np.ndarray) -> None:
        """A neuron's weights: # where a weight is large and above 0, - where it is large and below 0."""
        strong = np.abs(weights).max() * WORTH_DRAWING
        marks = []
        for weight in weights:
            marks.append("##" if weight > strong else "--" if weight < -strong else "  ")
        self.framed(marks)
