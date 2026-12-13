"""Keeping a trained network: the weights and biases of every layer, in one file."""

import os

import numpy as np

from neural_network.arrays.network import ArrayNetwork


class SavedNetwork:
    """One file that holds an array network's numbers, so a program can train once and answer many times."""

    def __init__(self, file: str):
        self.file = file

    def exists(self) -> bool:
        return os.path.exists(self.file)

    def save(self, network: ArrayNetwork) -> None:
        """Writes each layer's two arrays under the names weights_1, biases_1, weights_2 and so on."""
        numbers = {}
        for layer_number in range(len(network.layers)):
            numbers[f"weights_{layer_number + 1}"] = network.layers[layer_number].weights
            numbers[f"biases_{layer_number + 1}"] = network.layers[layer_number].biases
        # The folder is made if this is the first file to go into it.
        os.makedirs(os.path.dirname(self.file), exist_ok=True)
        np.savez(self.file, **numbers)

    def load_into(self, network: ArrayNetwork) -> None:
        """Puts the saved numbers into a network with the same layers, in place of the ones it has."""
        numbers = np.load(self.file)
        for layer_number in range(len(network.layers)):
            network.layers[layer_number].weights = numbers[f"weights_{layer_number + 1}"]
            network.layers[layer_number].biases = numbers[f"biases_{layer_number + 1}"]
