"""Release controls resolve only local project paths."""
from pathlib import Path
import pytest
from part5_exp.control_utils import provenance, paths


def test_root_is_local():
    assert paths.REASONING == Path(__file__).resolve().parents[1]
    assert paths.OUTPUTS == paths.REASONING/'outputs/experiments'


def test_custom_fit_root(tmp_path):
    run = tmp_path/'independent_fits/human/seed17'
    (run/'checkpoints').mkdir(parents=True)
    (run/'checkpoints/best.pt').touch()
    (run/'data').mkdir()
    for split in ('train', 'val', 'test'):
        (run/f'data/{split}.npz').touch()
    checkpoint, data = provenance.fit_paths('human', 17, tmp_path)
    assert checkpoint == run/'checkpoints/best.pt'
    assert data == run/'data'
    with pytest.raises(ValueError):
        provenance.fit_paths('unknown', 17, tmp_path)


def test_no_overwrite(tmp_path):
    path=tmp_path/'result.json'
    provenance.new_output(path)
    path.touch()
    with pytest.raises(FileExistsError):
        provenance.new_output(path)
