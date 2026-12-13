import pytest
from pytest import approx

np = pytest.importorskip("numpy")

from neural_network.arrays import main as program


def test_the_data_file_holds_the_36_mangoes_with_both_truths(two_answer_crate, show):
    mangoes = program.crate()
    show("inputs", mangoes.inputs.shape, "truths", mangoes.truths.shape)
    show("first mango", mangoes.inputs[0].tolist(), "truths", mangoes.truths[0].tolist())
    assert mangoes.inputs.shape == (36, 2)
    assert mangoes.truths.sum(axis=0).tolist() == [18, 12]  # 18 are ripe, 12 are sour
    for m in range(36):
        inputs, truths = two_answer_crate[m]
        assert mangoes.inputs[m].tolist() == inputs
        assert mangoes.truths[m].tolist() == truths


def test_training_in_six_batches_saves_a_network_that_run_reads_back(tmp_path, monkeypatch, capsys, show):
    # The saved network goes to a spare folder, and nothing waits, so a test run is quick and leaves nothing behind.
    monkeypatch.setattr(program, "TRAINED", str(tmp_path / "trained.npz"))
    monkeypatch.setattr(program, "PAUSE", 0)
    program.main(["train"])
    trained = program.saved_network()
    mangoes = program.crate()
    says_yes = trained.answer(mangoes.inputs) > 0.5
    right = (says_yes == (mangoes.truths == 1)).sum(axis=0).tolist()
    show("first neuron's weights", trained.layers[0].weights[:, 0].tolist(), "  right: ripe, sour", right)
    # 200 epochs of 6 steps each: further than one step an epoch gets (3.2905, 1.7503, and 28 ripe ones right).
    assert trained.layers[0].weights[:, 0].tolist() == approx([5.4772, 2.6614], abs=0.0001)
    assert right == [31, 36]

    program.main(["run", "0.9", "0.8"])
    program.main(["run"])
    printed = capsys.readouterr().out
    assert "batch size               6" in printed
    assert "batches per epoch        6   (so 6 steps in each epoch)" in printed
    assert "    0   1.4861  ####################" in printed and "  200   0.2939  ####  " in printed
    # One mango is worked through every neuron's sum, with its numbers in place.
    assert "neuron 2 = - 4.43 x 0.90 + 2.85 x 0.80 + 0.05 =  -1.66   ReLU -> 0.00" in printed
    assert "ripe?  yes  (1.00)" in printed and "sour?  no   (0.00)" in printed
    # The whole crate: a score for each question, then only the wrong answers.
    assert "ripe?       31 of 36       5" in printed and "sour?       36 of 36       0" in printed
    assert "      9     0.40     0.58   ripe?     no  (0.24)  yes" in printed
    assert printed.count("   ripe?     ") == 5


def test_run_before_train_says_to_train_first(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "TRAINED", str(tmp_path / "trained.npz"))
    with pytest.raises(SystemExit) as stopped:
        program.main(["run"])
    assert "Train one first" in str(stopped.value)


def test_show_is_not_a_command_any_more():
    with pytest.raises(SystemExit) as stopped:
        program.main(["show"])
    assert "train, then run" in str(stopped.value)
