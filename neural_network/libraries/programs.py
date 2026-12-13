"""Each library's own way to train the mango network in batches, keep it in a file, and ask it. Used by main.py."""

import os
from abc import ABC, abstractmethod

import numpy as np
import torch

from neural_network.arrays.main import new_network
from neural_network.batches import Batches
from neural_network.libraries.keras_network import KerasNetwork
from neural_network.libraries.torch_network import TorchNetwork, TorchTrainer

# These libraries average the loss over both answers of a mango, so their slopes are half the arrays' slopes.
# Twice the arrays' learning rate of 0.5 takes the same steps.
LEARNING_RATE = 1.0


class LibraryProgram(ABC):
    """The mango network in one library: 2 inputs, 3 ReLU neurons, 2 sigmoid answers, from the usual start."""

    name: str
    file_name: str

    def __init__(self, folder: str):
        self.file = os.path.join(folder, self.file_name)

    @abstractmethod
    def train(self, inputs: np.ndarray, truths: np.ndarray, epochs: int, batch_size: int) -> None: ...

    @abstractmethod
    def loss(self, inputs: np.ndarray, truths: np.ndarray) -> float: ...

    @abstractmethod
    def answers(self, inputs: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def save(self) -> None: ...

    @abstractmethod
    def load(self) -> None: ...


class TorchProgram(LibraryProgram):
    """PyTorch: the loop is written out in TorchTrainer, and the numbers are saved as a state dict."""

    name = "PyTorch"
    file_name = "trained_torch.pt"

    def __init__(self, folder: str):
        super().__init__(folder)
        self.network = TorchNetwork(inputs=2, hidden=3, answers=2)
        self.network.start_from(new_network())
        self.trainer = TorchTrainer(self.network, LEARNING_RATE)

    def train(self, inputs: np.ndarray, truths: np.ndarray, epochs: int, batch_size: int) -> None:
        inputs = torch.tensor(inputs)
        truths = torch.tensor(truths)
        batches = Batches(batch_size).cut(list(range(len(inputs))))
        for epoch in range(epochs):
            # One trip around TorchTrainer's loop for each batch: mangoes 1 to 6, then 7 to 12, and so on.
            for rows in batches:
                self.trainer.step(inputs[rows], truths[rows])

    def loss(self, inputs: np.ndarray, truths: np.ndarray) -> float:
        with torch.no_grad():
            return self.trainer.loss(self.network(torch.tensor(inputs)), torch.tensor(truths)).item()

    def answers(self, inputs: np.ndarray) -> np.ndarray:
        # no_grad: nothing is recorded, because no slopes are needed to answer.
        with torch.no_grad():
            return self.network(torch.tensor(inputs)).numpy()

    def save(self) -> None:
        torch.save(self.network.state_dict(), self.file)

    def load(self) -> None:
        self.network.load_state_dict(torch.load(self.file))

class KerasProgram(LibraryProgram):
    """Keras: one call to fit is the whole loop, and one call saves the weights."""

    name = "Keras"
    file_name = "trained_keras.weights.h5"

    def __init__(self, folder: str):
        super().__init__(folder)
        self.network = KerasNetwork(inputs=2, hidden=3, answers=2, learning_rate=LEARNING_RATE)
        self.network.start_from(new_network())

    def train(self, inputs: np.ndarray, truths: np.ndarray, epochs: int, batch_size: int) -> None:
        # fit cuts the batches itself. shuffle=False keeps them in the crate's order, as the other programs do.
        self.network.model.fit(inputs, truths, epochs=epochs, batch_size=batch_size, shuffle=False, verbose=0)

    def loss(self, inputs: np.ndarray, truths: np.ndarray) -> float:
        return float(self.network.model.evaluate(inputs, truths, batch_size=len(inputs), verbose=0))

    def answers(self, inputs: np.ndarray) -> np.ndarray:
        return self.network.answer(inputs)

    def save(self) -> None:
        self.network.model.save_weights(self.file)

    def load(self) -> None:
        self.network.model.load_weights(self.file)
