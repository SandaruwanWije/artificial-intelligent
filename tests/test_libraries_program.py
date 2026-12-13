from importlib.util import find_spec

import pytest
from pytest import approx

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
# Keras is not loaded here: the library picks what Keras runs on before it loads it.
if find_spec("keras") is None:
    pytest.skip("Keras is not installed", allow_module_level=True)

from neural_network.arrays import main as arrays_program
from neural_network.arrays.main import crate
from neural_network.libraries import main as program


def test_the_data_file_beside_the_program_holds_the_same_36_mangoes(two_answer_crate, show):
    mangoes = crate(program.MANGOES)
    show("inputs", mangoes.inputs.shape, "truths", mangoes.truths.shape)
    assert mangoes.inputs.shape == (36, 2)
    for m in range(36):
        inputs, truths = two_answer_crate[m]
        assert mangoes.inputs[m].tolist() == inputs
        assert mangoes.truths[m].tolist() == truths


@pytest.mark.parametrize("library", ["torch", "keras"])
def test_each_library_trains_in_six_batches_to_the_arrays_answers(library, tmp_path, monkeypatch, capsys, show):
    # The saved networks go to a spare folder, and nothing waits, so a test run is quick and leaves nothing behind.
    monkeypatch.setattr(program, "SAVED", str(tmp_path))
    monkeypatch.setattr(program, "PAUSE", 0)
    monkeypatch.setattr(arrays_program, "TRAINED", str(tmp_path / "trained.npz"))
    monkeypatch.setattr(arrays_program, "PAUSE", 0)
    program.main([library, "train"])
    arrays_program.main(["train"])
    trained = program.trained(library)
    mangoes = crate(program.MANGOES)
    answers = trained.answers(mangoes.inputs)
    by_arrays = arrays_program.saved_network().answer(mangoes.inputs)
    right = ((answers > 0.5) == (mangoes.truths == 1)).sum(axis=0).tolist()
    furthest_apart = float(np.abs(answers - by_arrays).max())
    show(trained.name, "right: ripe, sour", right, "  furthest from the arrays' answers", furthest_apart)
    # The same batches in the same order: the library took the arrays' 1,200 steps.
    assert furthest_apart < 0.0001
    assert right == [31, 36]

    program.main([library, "run", "0.9", "0.8"])
    program.main([library, "run"])
    printed = capsys.readouterr().out
    assert f"TRAIN with {trained.name}" in printed and "batches per epoch        6" in printed
    assert "    0   0.7431  ####################" in printed and "  200   0.1469  ####  " in printed
    assert "ripe?  yes  (1.00)" in printed and "sour?  no   (0.00)" in printed
    assert "ripe?       31 of 36       5" in printed


def test_run_before_train_says_to_train_first(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "SAVED", str(tmp_path))
    with pytest.raises(SystemExit) as stopped:
        program.main(["torch", "run"])
    assert "torch train" in str(stopped.value)
