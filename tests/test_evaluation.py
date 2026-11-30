import pytest

from pccl.evaluation import banded_rows, row_groups


def test_fig17_placement_on_6x6():
    # Fig. 17's heat map: two groups on a 6x6 Mesh occupy rows 1 (NPUs 6-11) and 4 (24-29).
    assert banded_rows(6, 2) == [1, 4]
    assert row_groups(6, 6, 2) == [list(range(6, 12)), list(range(24, 30))]


def test_every_row_when_groups_fill_the_mesh():
    assert banded_rows(8, 8) == list(range(8))


def test_too_many_groups():
    with pytest.raises(ValueError):
        banded_rows(4, 5)
