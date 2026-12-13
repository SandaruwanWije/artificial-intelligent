import pytest

np = pytest.importorskip("numpy")

from neural_network.digits import main as program


def test_run_before_train_says_to_train_first(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "TRAINED", str(tmp_path / "trained.npz"))
    with pytest.raises(SystemExit) as stopped:
        program.main(["show"])
    assert "Train one first" in str(stopped.value)


def test_one_epoch_is_saved_and_read_back_by_show_and_run(mnist, tmp_path, monkeypatch, capsys, show):
    # One epoch instead of ten, and a spare folder, so the test is quick and leaves nothing in the repo.
    monkeypatch.setattr(program, "TRAINED", str(tmp_path / "trained.npz"))
    monkeypatch.setattr(program, "EPOCHS", 1)
    monkeypatch.setattr(program, "PAUSE", 0)
    program.main(["train"])
    reader = program.saved_reader()
    right = reader.right(mnist.validation())
    show("after one epoch the saved reader reads", right, "of 10,000 validation pictures right")
    assert right == 9422

    program.main(["show"])
    program.main(["show", "12"])
    program.main(["run"])
    program.main(["run", "7"])
    printed = capsys.readouterr().out
    # The training table: the loss, the share of unseen pictures read right, and how many are still read wrong.
    assert "After each epoch the reader is tested on 10,000 pictures that it never trains on." in printed
    assert "      0   2.3911         8.7%        9,135   ####" in printed
    assert "      1   0.2100        94.2%          578   #######################" in printed
    assert "batch size              32" in printed and "batches per epoch    1,563   (so 1,563 steps in each epoch)" in printed
    # The reader from top to bottom, with the numbers each layer holds.
    assert "64 x 784 weights + 64 biases = 50,240 numbers" in printed
    assert "10 x 64 weights + 10 biases = 650 numbers" in printed
    assert "50,890 numbers in all" in printed
    # One neuron and one picture are drawn in a frame, 28 lines of 28 pixels.
    assert "Hidden neuron 12 of 64" in printed and "So it speaks most for" in printed
    assert printed.count("    +" + "-" * 56 + "+") == 4
    assert "The largest chance is for 4, so the reader says 4. The picture shows a 4. Right." in printed
    # The test pictures: a score, a line for each digit, and where to look next.
    assert "read right" in printed and "most often taken for" in printed
    assert "The mix up that happened most" in printed and "To look at one:  run " in printed
