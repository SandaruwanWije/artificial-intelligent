# Libraries

Nobody writes backpropagation by hand for every new network. A deep learning
library takes that work over. This idea builds the same small network with the
two best known libraries, PyTorch and Keras, and checks each against the
`arrays` version. The numbers stay the same. What changes is how much is
written.

| Who writes it | Plain loops | `arrays` | PyTorch | Keras |
|---------------|-------------|----------|---------|-------|
| The layers | you | you | the library | the library |
| The loss | you | you | the library | the library |
| The way back, every slope | you | you | the library | the library |
| The update | you | you | the library | the library |
| The loop | you | you | you | the library |

| Class | What it is |
|-------|------------|
| `TorchNetwork(inputs, hidden, answers)` | The network from PyTorch's own layers: `nn.Linear`, ReLU, `nn.Linear`, sigmoid, with one sigmoid neuron for each answer. `start_from(array_network)` copies an `ArrayNetwork`'s numbers into it |
| `TorchSlopes(loss)` | `slopes(network, inputs, truths)` lets PyTorch find every slope, and gives them back as the `LayerSlopes` the arrays use |
| `TorchTrainer(network, learning_rate)` | The loop: `step` is five lines, and `train(inputs, truths, epochs)` runs it |
| `KerasNetwork(inputs, hidden, answers, learning_rate)` | The same network as a Keras model. `start_from`, `answer`, and `train`, which is one call to `fit` |

PyTorch finds the slopes by automatic differentiation. It records every step
of the forward pass, and `loss.backward()` plays that record backwards,
multiplying each step's own slope into the next. That is the chain rule, so
the slopes are exact, not estimates.

Three details to know when comparing:

- **PyTorch keeps one row for each neuron.** Its hidden weights are (3, 2)
  where the arrays keep (2, 3). `start_from` and `TorchSlopes` turn them. Keras
  keeps one column for each neuron, like the arrays.
- **Both libraries use 32 bit numbers unless asked.** `TorchNetwork` asks for
  64 bit numbers, so it matches the arrays to about 15 decimals. `KerasNetwork`
  keeps Keras's own 32 bit numbers, and matches to about 7 decimals.
- **Both libraries average the loss over every answer.** With two answers for
  each of 36 mangoes, they average over all 72. The arrays add up each mango's
  two answers and average over the 36 mangoes. So the libraries' loss is half
  of ours, and so is every slope. With twice the learning rate, 1 where the
  arrays use 0.5, they take exactly the same steps.

```python
from neural_network.libraries import KerasNetwork, TorchNetwork, TorchTrainer

network = TorchNetwork(inputs=2, hidden=3, answers=2)
network.start_from(arrays)                              # an ArrayNetwork with the same shape
losses = TorchTrainer(network, learning_rate=1).train(mangoes.inputs, mangoes.truths, epochs=200)
losses[200]                                             # 0.1937, half of ArrayTrainer's 0.3875

keras_network = KerasNetwork(inputs=2, hidden=3, answers=2, learning_rate=1)
keras_network.start_from(arrays)
keras_network.train(mangoes.inputs, mangoes.truths, epochs=200)[200]   # 0.1937 again
```

PyTorch and Keras are in the `libraries` dependency group, which `uv` installs
by default. They are large. To leave them out, run `uv sync --no-group
libraries`, and this idea's tests are skipped. Keras does its sums with another
library underneath, and `keras_network.py` picks PyTorch for that.

`tests/test_libraries.py` checks the answers, the slopes and 200 epochs of
training against the arrays. `tests/test_libraries_program.py` checks the data
file and the program, with both libraries.

Uses: `arrays`.

Article: [Same network in PyTorch and Keras](https://byteblueprints.com/artificial-intelligence/ann/20_pytorch_ann/).

## Run it

This idea comes with a program, `main.py`, and its data, `data/mangoes.csv`:
the same 36 mangoes, one on each line. The first word picks the library,
`torch` or `keras`. From the top folder of the repo:

```bash
uv run python -m neural_network.libraries.main                      # everything, with PyTorch and then Keras
uv run python -m neural_network.libraries.main torch                # train, then run
uv run python -m neural_network.libraries.main torch train          # learn from the crate and save the network
uv run python -m neural_network.libraries.main keras run            # every mango of the crate, checked against the truth
uv run python -m neural_network.libraries.main keras run 0.9 0.8    # one mango of your own: how yellow, how soft
```

The program cuts the crate into 6 batches of 6 mangoes and takes a step after each batch, so an epoch is 6 steps. These are the batches of the `arrays` program, in the same order,
so both libraries end on its answers. The loss is half the arrays' loss on
every line, because these libraries average over both answers of a mango:

```text
TRAIN with PyTorch

  mangoes                 36
  batch size               6
  batches per epoch        6   (so 6 steps in each epoch)
  epochs                 200
  learning rate          1.0

  epoch   loss                            ripe? right    sour? right
      0   0.7431  ####################       19 of 36        6 of 36
     25   0.2259  ######                     29 of 36       36 of 36
     50   0.1955  #####                      31 of 36       36 of 36
     75   0.1791  #####                      31 of 36       36 of 36
    100   0.1751  #####                      31 of 36       36 of 36
    125   0.1731  #####                      31 of 36       36 of 36
    150   0.1652  ####                       30 of 36       36 of 36
    175   0.1547  ####                       30 of 36       36 of 36
    200   0.1469  ####                       31 of 36       36 of 36

  Saved in neural_network/libraries/data/trained_torch.pt
```

The table fills in one line each second. The training itself takes a blink, and the wait is there so you can watch the loss fall. Set `PAUSE` to 0 at the top of `main.py` to turn it off. The bar is the loss, and it shrinks as the network learns. The network is saved the way that library saves one: PyTorch writes `data/trained_torch.pt`, and Keras writes `data/trained_keras.weights.h5`.

`run 0.9 0.8` asks the trained network about one mango. The library does the sums itself, so only the answers are printed:

```text
RUN  One mango goes through the network Keras trained: yellow 0.90, soft 0.80

  ripe?  yes  (1.00)
  sour?  no   (0.00)
```

`run` with no numbers sends every mango of the crate through, checks both answers against the truth, and lists only the wrong ones:

```text
RUN  Each of the 36 mangoes in the crate goes through the network PyTorch trained.
     Its two answers are checked against the truth in data/mangoes.csv.

  question       right   wrong
  ripe?       31 of 36       5
  sour?       36 of 36       0

  Every wrong answer. An answer is a number from 0 to 1: above 0.50 the network says yes.

  mango   yellow     soft   question  it said     truth
      9     0.40     0.58   ripe?     no  (0.24)  yes
     15     0.42     0.63   ripe?     no  (0.45)  yes
     21     0.26     0.66   ripe?     no  (0.14)  yes
     28     0.24     0.77   ripe?     no  (0.34)  yes
     34     0.15     0.90   ripe?     no  (0.46)  yes
```

`programs.py` holds what differs between the two libraries: `TorchProgram`
and `KerasProgram`, each with `train`, `loss`, `answers`, `save` and `load`.
PyTorch gets its batches from a loop around `TorchTrainer.step`. Keras cuts
them itself, inside `fit`. `main.py` is the same steps for both. The printing
is the `AnswersReport` of `arrays`.

## See it work

```bash
uv run pytest tests/test_libraries.py
```

Each test prints its steps under its name, so you can watch the numbers move. For example:

```text
tests/test_libraries.py::test_the_slopes_pytorch_finds_are_the_slopes_worked_out_by_hand PASSED
      hidden weight slopes, row 1: by hand [0.0467, 0.143, -0.0869]   PyTorch [0.0234, 0.0715, -0.0435]
      sour? weight slopes:         by hand [0.1496, 0.0938, -0.0392]   PyTorch [0.0748, 0.0469, -0.0196]

tests/test_libraries.py::test_200_epochs_in_pytorch_follow_the_arrays_loss_at_every_step PASSED
      after epoch 0   arrays 1.4861   PyTorch 0.7431
      after epoch 1   arrays 1.4312   PyTorch 0.7156
      after epoch 50   arrays 0.6695   PyTorch 0.3347
      after epoch 100   arrays 0.4902   PyTorch 0.2451
      after epoch 200   arrays 0.3875   PyTorch 0.1937
      the furthest ours and twice theirs are ever apart 2.2e-16
```
