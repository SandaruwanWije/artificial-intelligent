# Digits

The first real problem for the library: reading handwritten digits. The
pictures are MNIST, 70,000 small grey pictures of the digits 0 to 9, each with
the digit it shows. A picture is 28 by 28 pixels, so the network gets 784
inputs. A digit is one of ten things, so it gives ten scores, and softmax turns
the scores into ten chances.

It builds on `arrays`. The `DigitReader` is an `ArrayNetwork`, the loss is an
`ArrayLoss`, and the `BatchTrainer` is an `ArrayTrainer`. The same
`ArrayBackpropagation` finds every slope. Only three things are new: the
pictures, softmax, and steps on small batches.

| Class | What it is |
|-------|------------|
| `MnistFile(path)` | The MNIST file. `download()` fetches it once. `training()`, `validation()` and `test()` give the three piles: 50,000, 10,000 and 10,000 pictures |
| `DigitPictures(pictures, labels)` | Pictures as arrays: `inputs` (one row of 784 numbers from 0 to 1 for each picture), `truths` (one row of ten, a 1 at the true digit) and `labels` |
| `Softmax` | `chances(scores)` turns each row of scores into chances that add up to 1 |
| `SoftmaxCrossEntropy` | The loss for scores: softmax, then the surprise at the chance of the true class. Its slope for every score is the chance minus the truth |
| `ArrayNoBend` | An activation that changes nothing, for a last layer that gives raw scores. Ready made as `ARRAY_NO_BEND` |
| `DigitReader(hidden_neurons, random)` | The network: 784 inputs, a ReLU layer, ten scores. `chances(inputs)`, `digits(inputs)` and `right(pictures)` |
| `BatchTrainer(network, backpropagation, gradient_descent)` | An `ArrayTrainer` with `epoch(inputs, truths, batch_size, shuffle)`: a new order, then one step for every batch. `train_and_validate` keeps both losses after every epoch |
| `Confusion(labels, read)` | `counts[true][read]` for every pair, `right()`, and `worst_mix_up()` |

The shapes, with 64 hidden neurons and a batch of 32 pictures:

| Array | Shape |
|-------|-------|
| a batch of `inputs` | (32, 784) |
| hidden `weights` | (784, 64) |
| score `weights` | (64, 10) |
| the scores, and the chances | (32, 10) |
| numbers to learn | 784 × 64 + 64 + 64 × 10 + 10 = 50,890 |

## Run it

This idea comes with a program, `main.py`. From the top folder of the repo:

```bash
uv run python -m neural_network.digits.main            # train, then show, then run
uv run python -m neural_network.digits.main train      # learn from the 50,000 training pictures and save the reader
uv run python -m neural_network.digits.main show       # the saved reader from top to bottom, and the numbers each layer holds
uv run python -m neural_network.digits.main show 12    # hidden neuron 12 of 64: its 784 weights, drawn like a picture
uv run python -m neural_network.digits.main run        # the 10,000 test pictures, checked against the truth, digit by digit
uv run python -m neural_network.digits.main run 9      # test picture 9 of 10,000, and the chance it gives each digit
```

`train` fetches the pictures the first time (see below). Then it says what it
will do, and prints one line for each epoch:

```text
TRAIN

  pictures            50,000
  batch size              32
  batches per epoch    1,563   (so 1,563 steps in each epoch)
  epochs                  10
  learning rate          0.1

  After each epoch the reader is tested on 10,000 pictures that it never trains on.

  epoch   loss     read right   read wrong   (each # is 25 pictures read wrong)
      0   2.3911         8.7%        9,135   ##############################...
      1   0.2100        94.2%          578   #######################
      2   0.1452        95.8%          423   #################
      3   0.1099        96.7%          328   #############
      4   0.0896        97.0%          302   ############
      5   0.0734        97.2%          285   ###########
      6   0.0789        96.8%          315   #############
      7   0.0564        97.4%          263   ###########
      8   0.0540        97.3%          265   ###########
      9   0.0452        97.4%          261   ##########
     10   0.0394        97.4%          257   ##########

  Saved in neural_network/digits/data/trained.npz
```

A batch is 32 pictures, so one epoch is 1,563 batches and 1,563 steps. The table fills in one line each second. An epoch takes about a second, and the wait is there so you can watch the loss fall. Set `PAUSE` to 0 at the top of `main.py` to turn it off. Each `#` is 25 pictures still read wrong, so the bar shrinks as the reader learns. The reader is saved in `data/trained.npz`, beside the program.

`show` follows a picture through the trained reader, from top to bottom:

```text
SHOW  The trained reader. A picture goes in at the top, and a digit comes out at the bottom.

  a picture      28 x 28 = 784 pixels, each from 0 (paper) to 1 (ink)
      |
  layer 1        64 neurons. Each one reads all 784 pixels.
      |          64 x 784 weights + 64 biases = 50,240 numbers
  layer 2        10 neurons, one for each digit. Each one reads the 64 outputs of layer 1.
      |          10 x 64 weights + 10 biases = 650 numbers
  10 chances     one for each digit, and together they add up to 1
      |
  the answer     the digit with the largest chance

  50,890 numbers in all, and training set every one of them.
  To look inside one neuron of layer 1:  show 12
```

`show 12` looks inside one neuron of layer 1, from 1 to 64. Its 784 weights are drawn like the picture it reads. Neuron 12 likes ink just left of the middle. When it is on, it speaks for 7 and against 9:

```text
SHOW  Hidden neuron 12 of 64 in the trained reader

  It holds one weight for each of the 784 pixels. Here they are, laid out like the picture it reads:
    #  ink here pushes the neuron on
    -  ink here pushes it off
       blank: ink here hardly matters

    +--------------------------------------------------------+
    |                                              --        |
    |                                          ##            |
    |                                                        |
    |                                                        |
    |      ##        ##    ##        --                      |
    |                ##      --      ##  --                  |
    |            ########      ----    ----                  |
    |              ##    ####      --            ##  --      |
    |        ##    ##                    --                  |
    |                              --                        |
    |        ----            --                              |
    |        ------      ------  ##    --      ##            |
    |--      ----------------    ##                          |
    |        ----------------  ####  ##      ##              |
    |        --  --------  ######                            |
    |              --    ########        ##    ####          |
    |              ##  ##########        ########    ##      |
    |          ##      ##########        ##      ##          |
    |              ############      --                      |
    |                ##########              --              |
    |                ##                          --          |
    |              ##  --                ----                |
    |                      ####        ----                  |
    |                                    --                  |
    |                                    --------    --      |
    |            --            ------    --  --  --          |
    |  ##    ##                ----                          |
    |                                                        |
    +--------------------------------------------------------+

  When it is on, it raises or lowers the score of each digit:
    0  -0.38  ----
    1  +0.18  ++
    2  +0.37  ++++
    3  +0.15  ++
    4  -0.02
    5  -0.12  -
    6  +0.22  ++
    7  +0.90  +++++++++
    8  +0.13  +
    9  -1.51  ---------------

  So it speaks most for 7 and most against 9.
```

`run` sends the 10,000 test pictures through, which the training never saw, and checks each digit on its own:

```text
RUN  Each of the 10,000 test pictures goes through the trained reader.
     It never saw them in training. What it reads is checked against the digit each one shows.

  read right    9,774 of 10,000   97.7%
  read wrong      226

  digit   pictures   read right            most often taken for
      0        980      973    99.3%      8   (4 times)
      1      1,135    1,128    99.4%      2   (3 times)
      2      1,032    1,009    97.8%      3   (5 times)
      3      1,010      992    98.2%      2   (5 times)
      4        982      971    98.9%      9   (7 times)
      5        892      867    97.2%      3   (11 times)
      6        958      932    97.3%      0   (7 times)
      7      1,028      994    96.7%      9   (12 times)
      8        974      929    95.4%      3   (14 times)
      9      1,009      979    97.0%      3   (8 times)

  The mix up that happened most: the digit 8 read as 3, 14 times.
  The first pictures it read wrong: 9, 105, 150, 242, 248, 260. To look at one:  run 9
```

`run 9` draws one test picture, from 1 to 10,000, with the chance the reader gives each digit. Picture 9 is the first one it reads wrong:

```text
RUN  Test picture 9 of 10,000 goes through the trained reader.

    +--------------------------------------------------------+
    |                                                        |
    |                                                        |
    |                                                        |
    |                                                        |
    |                                    ......  ++....      |
    |                              ..++**######**######      |
    |                        ..++######################      |
    |                        ..##############**********      |
    |                  ++..  ..######**++..                  |
    |                **##..    ..                            |
    |              **##++                                    |
    |            ++####                                      |
    |          ..##**                                        |
    |          ++##**                                        |
    |          ######++..                                    |
    |          ##########++..++........                      |
    |          ++########################**                  |
    |            ..****####################++                |
    |                  ....**##############**                |
    |                      ++####++..**####**                |
    |                      ..######**######++                |
    |                        **##########**                  |
    |                          **####**++                    |
    |                            ..++                        |
    |                                                        |
    |                                                        |
    |                                                        |
    |                                                        |
    +--------------------------------------------------------+

  The chance the reader gives each digit:
    0   0.00
    1   0.00
    2   0.00
    3   0.00
    4   0.00
    5   0.06  ##
    6   0.79  ########################
    7   0.00
    8   0.14  ####
    9   0.00

  The largest chance is for 6, so the reader says 6. The picture shows a 5. Wrong.
```

`report.py` holds the printing, and `drawing.py` the two drawings: a picture,
and a neuron's weights. The reader is saved and read back with the
`SavedNetwork` of `arrays`.

## Get the pictures

The file is not part of the repo. The program fetches it the first time it
runs. To fetch it yourself, once, about 11 MB, into `data/`:

```bash
uv run python -c "from neural_network.digits import MnistFile; MnistFile('data/mnist.npz').download()"
```

Until it is there, the tests that need it are skipped.

```python
from random import Random

from neural_network.arrays import ArrayBackpropagation
from neural_network.batches import Shuffle
from neural_network.digits import BatchTrainer, Confusion, DigitReader, MnistFile, SoftmaxCrossEntropy
from neural_network.gradient_descent import GradientDescent

file = MnistFile("data/mnist.npz")
training, validation, test = file.training(), file.validation(), file.test()

reader = DigitReader(hidden_neurons=64, random=Random(1))
trainer = BatchTrainer(reader, ArrayBackpropagation(SoftmaxCrossEntropy()), GradientDescent(learning_rate=0.1))
shuffle = Shuffle(Random(101))
for epoch in range(10):
    trainer.epoch(training.inputs, training.truths, batch_size=32, shuffle=shuffle)

reader.right(validation)                                     # 9743 of 10,000
reader.right(test)                                           # 9774 of 10,000
Confusion(test.labels, reader.digits(test.inputs)).worst_mix_up()   # (8, 3, 14): 14 eights read as a 3
```

That run takes about 9 seconds on one laptop. How the reader does on the
validation pile as it trains:

| Steps taken | Pictures seen | Right, of 10,000 |
|-------------|---------------|------------------|
| 0 | 0 | 865 |
| 5 | 160 | 2,711 |
| 15 | 480 | 5,366 |
| 40 | 1,280 | 7,945 |
| 1,563 (1 epoch) | 50,000 | 9,422 |
| 4,689 (3 epochs) | 150,000 | 9,672 |
| 15,630 (10 epochs) | 500,000 | 9,743 |

One weakness is worth knowing. Every pixel has its own weights, so the reader
only knows a stroke in the place where it saw it. Slide every test picture 2
pixels to the right and it reads 8,542 right. At 4 pixels it reads 4,191.

`tests/test_digits.py` checks softmax and its slope by hand and against a
nudge, every kind of slope of the reader against a nudge, and one epoch on the
real pictures.

`tools/export_digit_reader.py` runs the training above and writes the pictures
and weights the article's animations draw.

Uses: `arrays`, `batches`, `initialization`, `training`.

Article: [MNIST digit classifier](https://byteblueprints.com/artificial-intelligence/ann/21_mnist/).

## See it work

```bash
uv run pytest tests/test_digits.py
```

Each test prints its steps under its name, so you can watch the numbers move. For example:

```text
tests/test_digits.py::test_softmax_turns_scores_into_chances_that_add_up_to_1 PASSED
      scores [2.0, 1.0, 0.0]
      e to the power of each [7.3891, 2.7183, 1.0]   together 11.1073
      chances [0.6652, 0.2447, 0.09]   together 1.0

tests/test_digits.py::test_the_slope_of_every_score_is_its_chance_minus_its_truth PASSED
      chances [0.6652, 0.2447, 0.09]   truths [0.0, 1.0, 0.0]
      slopes  [0.6652, -0.7553, 0.09]

tests/test_digits.py::test_one_epoch_reads_most_digits_right PASSED
      right before training: 865 of 10,000 validation pictures
      right after one epoch: 9422   worst mix up (true, read, times) (9, 4, 43)
```
