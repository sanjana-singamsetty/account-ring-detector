import numpy as np
import pandas as pd

from rings.features import graph_features


def test_future_edges_do_not_change_features():
    A = pd.DataFrame({"account": [0, 1, 2], "created": [0.0, 0.2, 5.0], "ring": [-1, -1, -1],
                      "email_age_days": [500.0, 30.0, 10.0], "profile_fields": [5, 3, 2],
                      "first_order_value": [10.0, 20.0, 30.0], "signup_hour": [10.0, 11.0, 12.0]})
    E = pd.DataFrame([(0, "device", "d1", 0.0), (1, "device", "d1", 0.2), (0, "card", "c1", 0.0),
                      (1, "card", "c2", 0.2), (2, "device", "d2", 5.0), (2, "card", "c3", 5.0)],
                     columns=["account", "kind", "value", "time"])
    base = graph_features(A, E)
    # account 2 joins card c1 later (day 5) and a future login of account 1 reuses d2: neither exists at
    # accounts 0/1's prediction time (sign-up + 1 day)
    E2 = pd.concat([E, pd.DataFrame([(2, "card", "c1", 5.0), (1, "device", "d2", 6.0)], columns=E.columns)])
    after = graph_features(A, E2)
    np.testing.assert_array_equal(base.iloc[:2].to_numpy(), after.iloc[:2].to_numpy())
    assert base.loc[0, "shared_device"] == 1 and base.loc[0, "neighbors"] == 1
    leaky = graph_features(A, E2, ignore_time=True)
    assert leaky.loc[0, "neighbors"] == 2  # the leaky version sees the future link
