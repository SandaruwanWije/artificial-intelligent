# Arrays

The rest of the library works out a network one number at a time, with loops.
That is the clearest way to see what happens, and it is slow. This idea holds
the same network as NumPy arrays: the examples as the rows of one array, and
each layer's weights as the columns of another. A whole layer, for every
example, is then one line.

It builds on the plain pieces. An `ArrayLayer` is made from a `Layer`, and the
`ArrayTrainer` steps with the same `GradientDescent`. The numbers it gives are
the plain library's numbers.

| Class | What it is |
|-------|------------|
| `ExampleArrays(examples)` | The examples as two arrays: `inputs` and `truths`, one row for each example |
| `ArrayLayer(layer, activation)` | A layer as two arrays: `weights` with one column for each neuron, and `biases` |
| `ArrayNetwork(layers)` | Layers in a row. `answer(inputs)` gives every example's answer |
| `ArrayActivation` | The base class: `value(totals)` and `slope(totals)` for a whole array. `ArrayReLU` and `ArraySigmoid` are its two curves, ready made as `ARRAY_RELU` and `ARRAY_SIGMOID` |
| `ArrayForwardPass(network, inputs)` | Every example forward. Keeps an `ArrayStep` (inputs, totals, outputs) for each layer |
| `ArrayLoss` | The base class: `costs`, `slopes` and `average`. `ArrayCrossEntropy` is the loss for answers between 0 and 1 |
| `ArrayBackpropagation(loss)` | `slopes(network, inputs, truths)` gives one `LayerSlopes` per layer. Each slope is the average over the examples |
| `ArrayTrainer(network, backpropagation, gradient_descent)` | `step`, `loss`, and `train(inputs, truths, epochs)`, with every example in each step |

The shapes are the thing to follow. With 36 examples, 2 inputs, 3 hidden
neurons and 2 answers:

| Array | Shape |
|-------|-------|
| `inputs` | (36, 2) |
| hidden `weights` | (2, 3) |
| hidden `totals`, `inputs @ weights + biases` | (36, 3) |
| output `weights` | (3, 2) |
| the answers | (36, 2) |
| hidden weight slopes, `inputs.T @ at_totals` | (2, 3), like the weights they move |

```python
from neural_network.arrays import (ARRAY_RELU, ARRAY_SIGMOID, ArrayBackpropagation, ArrayCrossEntropy,
                                   ArrayLayer, ArrayNetwork, ArrayTrainer, ExampleArrays)
from neural_network.gradient_descent import GradientDescent

hidden, output = network.layers                      # a plain Network: 2 inputs, 3 ReLU, 2 sigmoid
arrays = ArrayNetwork([ArrayLayer(hidden, ARRAY_RELU), ArrayLayer(output, ARRAY_SIGMOID)])
mangoes = ExampleArrays(examples)                    # inputs (36, 2), truths (36, 2)

trainer = ArrayTrainer(arrays, ArrayBackpropagation(ArrayCrossEntropy()), GradientDescent(learning_rate=0.5))
losses = trainer.train(mangoes.inputs, mangoes.truths, epochs=200)   # 1.4861 down to 0.3875
```

On one laptop, those 200 epochs take about 110 ms with the plain `Trainer` and
about 10 ms with the arrays. With 2,000 examples and 64 hidden neurons, one
epoch takes about 380 ms with loops and 3.3 ms with arrays.

This idea needs a package. NumPy is in the `arrays` dependency
group, which `uv` installs by default. Without NumPy, its tests are skipped.

`tests/test_arrays.py` checks every total, answer and slope against the plain
network, and that 200 epochs end on the plain trainer's numbers.
`tests/test_arrays_program.py` checks the data file and the program.

Uses: `network`, `gradient_descent`.

Article: [ANN from scratch in NumPy](https://byteblueprints.com/artificial-intelligence/ann/19_numpy_ann/).

## Run it

This idea comes with a program, `main.py`, and its data, `data/mangoes.csv`:
the 36 mangoes, one on each line, with how yellow and how soft each is, and
whether it is ripe and whether it is sour. From the top folder of the repo:

```bash
uv run python -m neural_network.arrays.main                # train, then run
uv run python -m neural_network.arrays.main train          # learn from the crate and save the network
uv run python -m neural_network.arrays.main run            # every mango of the crate, checked against the truth
uv run python -m neural_network.arrays.main run 0.9 0.8    # one mango of your own, worked through every neuron
```

The program cuts the crate into 6 batches of 6 mangoes and takes a step after each batch, so an epoch is 6 steps. `train` says so, then prints the loss as it falls:

```text
TRAIN

  mangoes                 36
  batch size               6
  batches per epoch        6   (so 6 steps in each epoch)
  epochs                 200
  learning rate          0.5

  epoch   loss                            ripe? right    sour? right
      0   1.4861  ####################       19 of 36        6 of 36
     25   0.4519  ######                     29 of 36       36 of 36
     50   0.3911  #####                      31 of 36       36 of 36
     75   0.3583  #####                      31 of 36       36 of 36
    100   0.3503  #####                      31 of 36       36 of 36
    125   0.3463  #####                      31 of 36       36 of 36
    150   0.3304  ####                       30 of 36       36 of 36
    175   0.3094  ####                       30 of 36       36 of 36
    200   0.2939  ####                       31 of 36       36 of 36

  Saved in neural_network/arrays/data/trained.npz
```

The table fills in one line each second. The training itself takes a blink, and the wait is there so you can watch the loss fall. Set `PAUSE` to 0 at the top of `main.py` to turn it off. The bar is the loss, and it shrinks as the network learns. The trained network is saved in `data/trained.npz`, which `run` reads back.

`run 0.9 0.8` works one mango through the trained network, with its numbers in place: 0.9 yellow and 0.8 soft. Each line is one neuron's sum, and these five sums are the whole network.

```text
RUN  One mango goes through the trained network: yellow 0.90, soft 0.80

  Layer 1
    neuron 1 =   5.48 x 0.90 + 2.66 x 0.80 - 2.45 =   4.60   ReLU -> 4.60
    neuron 2 = - 4.43 x 0.90 + 2.85 x 0.80 + 0.05 =  -1.66   ReLU -> 0.00
    neuron 3 = - 2.42 x 0.90 + 4.26 x 0.80 - 0.58 =   0.65   ReLU -> 0.65

  Layer 2
    ripe?    =   2.31 x 4.60 - 1.42 x 0.00 + 2.52 x 0.65 - 6.44 =   5.83   Sigmoid -> 1.00
    sour?    = - 4.36 x 4.60 + 4.82 x 0.00 + 3.08 x 0.65 - 2.02 = -20.08   Sigmoid -> 0.00

  (Shown to two places. The program keeps every digit.)

  ripe?  yes  (1.00)
  sour?  no   (0.00)
```

`run` with no numbers sends every mango of the crate through, checks both answers against the truth, and lists only the wrong ones:

```text
RUN  Each of the 36 mangoes in the crate goes through the trained network.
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

Six steps in an epoch get further than one: `ArrayTrainer.train`, which takes
one step on the whole crate, ends at a loss of 0.3875 with 28 ripe ones right.

To train on your own mangoes, add lines to `data/mangoes.csv`. `report.py`
holds the printing, so `main.py` reads as the steps themselves: read the
crate, build the network, cut the batches, train, save, load, answer.

## See it work

```bash
uv run pytest tests/test_arrays.py
```

Each test prints its steps under its name, so you can watch the numbers move. For example:

```text
tests/test_arrays.py::test_one_step_gives_all_three_totals_for_four_mangoes PASSED
      mango [0.61, 0.66]   totals [0.324, 0.577, 0.264]   outputs [0.324, 0.577, 0.264]
      mango [0.06, 0.8]   totals [-0.172, 0.538, 0.664]   outputs [0.0, 0.538, 0.664]
      mango [0.86, 0.47]   totals [0.6, 0.481, 0.019]   outputs [0.6, 0.481, 0.019]
      mango [0.38, 0.41]   totals [0.24, 0.283, 0.277]   outputs [0.24, 0.283, 0.277]

tests/test_arrays.py::test_training_ends_on_the_plain_trainers_numbers PASSED
      loss after 200 epochs: arrays 0.3875   plain 0.3875
      first neuron's weights: arrays [3.2905, 1.7503]   plain [3.2905, 1.7503]
```
