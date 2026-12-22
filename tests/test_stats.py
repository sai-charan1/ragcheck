import pytest

from ragcheck.compare import compare_runs
from ragcheck.stats import bootstrap_mean_ci, cohens_kappa, mcnemar_exact, wilson_interval


def test_wilson_matches_known_values_and_edges():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4) and high == pytest.approx(0.9433, abs=1e-4)
    assert wilson_interval(10, 10)[0] < 0.75  # 10 out of 10 is not proof of 100%
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("regressed,fixed,p", [(0, 0, 1.0), (1, 0, 1.0), (5, 0, 0.0625), (6, 0, 0.03125), (3, 3, 1.0), (1, 9, 0.021484375)])
def test_mcnemar_exact(regressed, fixed, p):
    assert mcnemar_exact(regressed, fixed) == pytest.approx(p)
    assert mcnemar_exact(fixed, regressed) == pytest.approx(p)


def test_bootstrap_is_repeatable_and_brackets_the_mean():
    diffs = [1.0, 0.0, 0.0, -1.0, 1.0, 1.0]
    ci = bootstrap_mean_ci(diffs)
    assert ci == bootstrap_mean_ci(diffs)
    assert ci[0] <= sum(diffs) / 6 <= ci[1]
    assert bootstrap_mean_ci([1.0]) is None


def test_kappa():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohens_kappa([True, True], [True, True]) is None
    with pytest.raises(ValueError):
        cohens_kappa([True], [])


def _run(outcomes):
    return {"summary": {}, "results": [{"id": str(i), "passed": bool(p)} for i, p in enumerate(outcomes)]}


def test_max_p_gate_ignores_noise_but_not_a_real_drop(tmp_path):
    import json

    from ragcheck.cli import main

    paths = {}
    for name, outcomes in {"base": [1] * 20, "noise": [0] + [1] * 19, "broken": [0] * 8 + [1] * 12}.items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(_run(outcomes)))
    base = str(paths["base"])
    assert main(["compare", base, str(paths["noise"])]) == 1
    assert main(["compare", base, str(paths["noise"]), "--max-p", "0.05"]) == 0
    assert main(["compare", base, str(paths["broken"]), "--max-p", "0.05"]) == 1
    assert main(["compare", str(paths["broken"]), base, "--max-p", "0.05"]) == 0  # a real improvement is not a failure
    assert compare_runs(_run([1] * 20), _run([0] * 8 + [1] * 12))["pass_rate_change"] == -0.4
