from types import SimpleNamespace
import numpy as np


def test_joined_chains_rank_targets_not_hsps_and_keep_stable_ties():
    from parallax._compact import Chains, JoinedChains

    # Query zero has no hits, one exceeds the target budget (two targets
    # tie on name and score), and two has extra HSPs but stays in budget.
    tables = []
    for bi, tag in enumerate(("q", "alpha", "alpha")):
        block = SimpleNamespace(block_id=bi, global_t_offset=bi, names=[tag],
                                t_offsets=np.array([0, 100], dtype=np.int64))
        which = [1, 1, 2, 2] if bi < 2 else [1, 1]
        rows = np.zeros((len(which), 15), dtype=np.int32)
        rows[:, 1] = np.asarray(which) * 2
        rows[:, 2] = np.arange(len(rows))
        rows[:, 6:15] = [0, 6, 0, 2, 3, 3, 0, 0, 0]
        scores = np.array([[1e-8, 10], [1e-7, 9], [1e-5/(bi+1), 8], [0.1, 1]])[:len(rows)]
        tables.append(Chains(block, ["empty", "tied", "multiple"], [90] * 3,
                             np.array([0, 0, 2, len(which)]), rows, scores))
    joined = JoinedChains(3, 2)
    for table in tables:
        joined.add(table)
    assert not joined[0]
    assert joined[1] == tables[1][1] + tables[2][1]
    assert joined[2] == tables[0][2] + tables[1][2]
    assert list(joined) == [[], joined[1], joined[2]]
    assert joined.expand(1, 1e-7) == [tables[1][1][0], tables[2][1][0]]
    assert joined.expand(2, 1e-6) == []
