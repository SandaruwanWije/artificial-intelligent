# How the library is built

The repo is one small neural network library. Each new article adds the piece
it teaches. Nothing else goes in: no pictures, no printed reports, no programs
to run. The tests are how you see a piece work. The one exception is the
program of a hands on idea, described under "A program to run" below.

## Layout

```
neural_network/
  <idea>/
    __init__.py     imports the idea's classes, so users write
                    from neural_network.<idea> import <Class>
    <idea>.py       the classes
    README.md       what the idea is, its classes, a short example, its test file
    main.py         only in a hands on idea: the program that trains and runs
    report.py       only beside a main.py: its printing
    data/           only beside a main.py: the small examples it learns from
tests/
  conftest.py       shared test networks and examples (the mango network, the crates)
  test_<idea>.py    one file per idea, using the real pieces together
tools/
  check_article.py  checks a blog post's Project tab against the code
  export_*.py       train the digit reader and write the numbers the blog draws
data/
  mnist.npz         the MNIST pictures, fetched once and not part of the repo
```

## Classes

- **Every idea is a class named after it**: `Neuron`, `Perceptron`,
  `Activation`, `Network`, `ForwardPass`, `Loss`, `GradientDescent`,
  `Backpropagation`, `Trainer`. Its methods are what the idea does
  (`total`, `output`, `guess`, `learn`, `slope`, `step`).
- **Build on the pieces that are already there.** A `Perceptron` is a
  `Neuron` with the `Step`. A `Network` is made of `Layer`s of `Neuron`s.
  `Trainer` uses `Backpropagation`, `BatchSlopes`, `WeightDecay`,
  `GradientClipping` and an `Optimizer`. Never write a second version of a piece.
- **Families share a base class.** `Activation`, `Loss`, `Optimizer`,
  `Initialization` and `Normalization` are abstract. A new curve, loss, optimizer or starting
  rule is a new subclass, never an `if` on a name. A new kind of layer is a
  subclass of `Layer`, as `Normalization` is.
- **Only what the idea needs.** No helpers for printing or drawing, no extra
  options. Keep each class as small as it can be and still be right.
- **No loose functions** in the library. Ready made instances are fine
  (`RELU`, `SIGMOID`, `NO_LIMIT`, `NO_DECAY`, `NO_DROPOUT`, `NO_LAYERS`).
- Plain Python lists, `math` and `random`. No other packages. Anything random
  takes a `random.Random(seed)` that is passed in, so the same seed gives the
  same numbers every run.
- **Plain steps, not clever code.** The library is for seeing what happens,
  not for speed. Use `for` loops with an index, `if`, `append`, and `+ - * /`.
  Give each in between number a name (`total`, `miss`, `blame_at_total`). No list
  comprehensions, `sum`, `zip`, `enumerate`, `max`, `**` or one line `if`
  expressions. `math.exp`, `math.log`, `math.sqrt` and `math.tanh` are fine.
  A short comment may say what a step means.
- Easy names a beginner can guess. One line docstring per class. Type hints.
  Files under about 100 lines.

## The ideas that use a package

Two ideas teach a tool, so they use it, and two more are built on the first
of those. Everything else above still holds for them: classes, base classes
for families (`ArrayActivation`, `ArrayLoss`, `Schedule`, `Search`), one line
docstrings, type hints, named in between numbers, no loose functions, ready
made instances (`ARRAY_RELU`, `ARRAY_SIGMOID`, `ARRAY_NO_BEND`).

- **`arrays` uses NumPy.** Its point is that one line does a whole layer for
  every example. So where the plain library has a loop over examples or
  neurons, `arrays` has one whole array step: `@`, `.T`, `np.maximum`,
  `np.exp`, `np.log`, `np.where`, `.sum(axis=0)`, `.shape`. It still loops over
  the layers, and it still names each in between array (`totals`,
  `at_totals`, `weight_slopes`).
- **`libraries` uses PyTorch and Keras.** Its point is how little is left to
  write, so its classes are written the way those libraries are normally
  used: an `nn.Module` with a `forward`, a `keras.Sequential`.
- **`digits` and `tuning` are the first real job, so they build on `arrays`.**
  A network that reads handwritten digits has 50,890 numbers to learn from
  50,000 pictures, which is far too slow with loops. The `DigitReader` is an
  `ArrayNetwork` and the `BatchTrainer` is an `ArrayTrainer`. They use NumPy
  the way `arrays` does, and the pieces of `tuning` that touch no array
  (`CurveReading`, `Dial`, the searches) are plain Python in plain steps.
- **They build on the plain pieces and are checked against them.** An
  `ArrayLayer` is made from a `Layer`. The `ArrayTrainer` steps with
  `GradientDescent`. `TorchNetwork` and `KerasNetwork` start from an
  `ArrayNetwork`. A `DigitReader` gets its starting weights from `He` and
  `Xavier`, and a `BatchTrainer` cuts its batches with `Shuffle` and
  `Batches`. Their tests compare every answer, slope and loss with the
  version before, or with a tiny nudge.
- **No plain idea may import them.** The plain library must work with no
  package installed. Each package sits in its own dependency group in
  `pyproject.toml` (`arrays`, `libraries`), and the tests of these ideas are
  skipped when their package is missing.
- **Real data stays out of the repo.** `MnistFile` fetches the pictures into
  `data/`, which git ignores. Tests that need them are skipped until the file
  is there, and every other test builds its own small examples. A file under
  `tools/` may run the library for a few minutes and write numbers for the
  blog. Apart from the `main.py` of a hands on idea, the library holds no program to run.

## A program to run

An idea that builds a whole network (`arrays`, `libraries` and `digits` so far) also holds
one program, so the network can be trained, looked at and used without
writing a test.

- **`main.py` is the program.** It reads the data, builds the network from the
  idea's classes, trains it, saves it, and answers. It has two commands,
  `train` and `run`, and with no command it does both. A network too large to
  read from one worked example gets a third, `show` (the digit reader). Run it
  with `uv run python -m neural_network.<idea>.main`.
- **`data/` sits beside it** and holds the small examples as a file anyone can
  open and add to (`mangoes.csv`). What a run leaves there (`trained*`) is
  ignored by git. Large real data still stays out of the repo: the digit
  reader's program reads the MNIST file from the top `data/` folder.
- **`report.py` holds the printing**, as a class, so `main.py` reads as the
  steps themselves. A later program prints with the `AnswersReport` of `arrays`,
  or its `NetworkReport` when the network is held as arrays and is small enough to work out line by line. The digit reader has its own
  `DigitReport`: it holds 50,890 numbers, so it draws a neuron or a picture.
- **`SavedNetwork` in `arrays/saved.py` keeps a trained array network in a
  file** and reads it back. Every program that trains arrays saves with it.
- **An idea with two tools has one `main.py`, and its first word picks the
  tool** (`main torch train`, `main keras run 0.9 0.8`). What differs between
  the tools sits in `programs.py`, as subclasses of one base class
  (`LibraryProgram`: `train`, `loss`, `answers`, `save`, `load`).
- **What it prints is for a beginner to read, not a log.** Each command starts
  with its name in capitals (`TRAIN`, `SHOW`, `RUN`) and a sentence that says
  what is about to happen. `train` first lists its settings, one on each line:
  how many examples, the batch size, the batches in an epoch, the epochs and
  the learning rate. The mango programs train in 6 batches of 6, in the crate's order, so every library takes the same steps. Then it prints a table, one line at a time, with a bar that shrinks as the network learns, and waits
  `PAUSE` seconds (1) after each line so the fall can be watched. A small
  network is not printed on its own: `run` works one example through every
  neuron's sum with its numbers in place
  (`neuron 1 = 5.48 x 0.90 + 2.66 x 0.80 - 2.45 = 4.60   ReLU -> 4.60`). A large one is shown as the path an example takes through it, top to
  bottom, with the numbers each layer holds, and one neuron or one picture is
  drawn in a frame. `show` prints
  the trained network only, not the one before training. `run` on many
  examples gives the score and a table of only the wrong answers, or, when
  there are thousands, a line for each kind of answer (each digit) and where to look next. Plain characters only, so
  it prints the same in every terminal.
- This is the only place for loose functions and for printing. The program
  uses the idea's classes and adds no second version of any piece. Its numbers
  are the numbers of the tests.
- `tests/test_<idea>_program.py` checks the data file against the shared
  examples, and that the program trains, saves and reads back the same network.

## The code stands on its own

Anyone should be able to use the library without reading the articles. The
code and the tests never mention an article, the blog or a chapter. Only
README files link to the articles.

## Tests

Each idea has `tests/test_<idea>.py`. A test builds the real pieces and checks
a result someone could work out by hand. Slopes are also checked against a
tiny nudge. `uv run pytest` must pass before anything is committed.

Tests also show how the piece works inside. A test takes the `show` fixture
from `tests/conftest.py` and calls it at each step, for example
`show("after:  weights", perceptron.weights, "bias", perceptron.bias)`.
Each line is printed under the test's name when the tests run (floats are
rounded to 4 places). Show the numbers someone would follow by hand: inputs,
totals, errors, weights before and after. Check the in between numbers with
`assert` too, not only the last one. `uv run pytest -q` hides the steps.

## Writing the Project tab

A blog post holds a `<ProjectVersion>` block after its `</TextVersion>`. It
explains the library code of the piece the post adds, simply and briefly.
Tests and how to run them live only in the README files, never in the tab:
no test code, no test output, no run commands.

1. One or two sentences: which piece this is and what it builds on.
2. `## Where it is`: a short table of the classes and their files.
3. `## Walk through the code`: one step for every class the post adds, so
   each one is explained, not only a few examples. Each is a bold lead
   in sentence or two in plain words, then code quoted **word for word** from
   `neural_network/`. Always show the `class` line a method belongs to: when
   the method is further down, write the class line, then a line with only
   `...`, then the method. With only one step, leave out its number.

Write the math as formulas, not in words: `$...$` inside a sentence and
`$$...$$` on lines of their own (the blog draws them with KaTeX). Use the
usual symbols ($z$ for a total, $w_i$, $b$, $f(z)$, $\hat{y}$, $\eta$,
$\partial L / \partial w$). Under each formula, a `Where:` list defines every
symbol the tab has not defined yet: what it means in plain words, how to say
a Greek letter or mark ($\eta$ is eta, $\hat{y}$ is "y hat"), and which code
name holds it, for example "$\delta_j$ is the blame at the total,
`blame_at_total`". Keep the math's counting the same as the code's: Python counts
from 0, so write $\sum_i$ "for every input $i$" rather than $\sum_{i=1}^{n}$.

Plain language: short sentences, everyday words, no idioms, no dashes used
as punctuation. Then check the tab. Every code block must be found in the
library:

```bash
uv run python tools/check_article.py <path to the post's index.mdx>
```
