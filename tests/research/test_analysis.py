import pandas as pd
import pytest

from research.analyze import KEY, bootstrap


def test_stratification_keeps_seed_weights_and_pairs():
    index = pd.MultiIndex.from_tuples([(1, "a", 0), (1, "b", 0), (2, "c", 0)], names=KEY)
    data = pd.DataFrame({"fixed": [2, 2, -1], "varied": [-3, 3, 0]}, index=index)
    result = bootstrap(data, 200, 33)
    pd.testing.assert_frame_equal(result, bootstrap(data, 200, 33))
    fixed = result[(result.seed == "all") & (result["index"] == "fixed")].iloc[0]
    assert fixed.lower == fixed.difference == fixed.upper == 1
    with pytest.raises(ValueError):
        bootstrap(pd.concat([data, data]), 2, 33)
