# Retention campaigns · who responds because of an email?

A retention manager can contact one quarter of eligible customers. Ranking by likely visits may spend the budget on people who would return anyway.

[Hillstrom's randomized email challenge](https://github.com/W-Tran/uplift-modelling/tree/master/data/hillstrom) supplies historical assignments and outcomes. I compare the men's email arm with no email. The endpoint is a return visit during the experiment, a short-term engagement proxy. This dataset does not measure long-term churn.

## Decision rule

1. Reserve 30% by randomized arm. Keep post-contact variables out of the features.
2. Fit separate gradient-boosted classifiers in each arm. The difference in predicted visit probabilities estimates conditional uplift.
3. Freeze two equally sized lists by predicted response and uplift. Measure the treated-minus-control visit rate in each holdout list.

The interval describes sampling uncertainty within each selected group. The lists overlap, so comparing their intervals is insufficient to prove one strategy superior. For a launch, randomize between policies and measure net margin and unsubscribes. Historical effects may not transfer to another brand.

## Reproduce

From this repository, run the same container check as [GitHub Actions](https://github.com/Saksham06/retention-uplift/actions). Docker Compose downloads dependencies on first use.

~~~sh
docker compose up --build --abort-on-container-exit --exit-code-from lab
docker compose down -v
~~~

The lab runs [tests](test_lab.py) before the [experiment](run.py). The final JSON in the log records the result. Removing volumes clears only the disposable Compose project state.
