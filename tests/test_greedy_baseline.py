import numpy as np
import pytest

from scripts.local.analyze_greedy_baseline import PORTFOLIO, analyze
from tests.test_portfolio_opportunity import write_run


def test_greedy_follows_the_recently_accurate_surrogate(tmp_path):
    y = np.arange(10)

    def predictions(generation):
        # rf is perfect from generation 8 on; before that lq_linear is.
        good = 3 if generation >= 8 else 0
        return [y if i == good else y[::-1] for i in range(len(PORTFOLIO))]

    write_run(tmp_path, 1, generations=20, predictions=predictions)
    write_run(tmp_path, 8, generations=20, predictions=predictions)
    report = analyze(tmp_path, workers=1)
    row = next(r for r in report["per_function"] if r["function_id"] == 1 and r["metric"] == "kendall")
    # k=1 sees rf's accuracy at generations 8-9 and is right at every eligible state.
    assert row["greedy"]["1"]["regret"] == pytest.approx(0)
    # k=20 still averages lq_linear's early wins, so it chooses wrongly at first.
    assert row["greedy"]["20"]["regret"] > 0
    assert row["oracle_loss"] == pytest.approx(0)
