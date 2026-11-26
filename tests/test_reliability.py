import time

import pytest

from pygen.reliability import NodeTimeout, TransientError, call_with_timeout, with_retry


def flaky(fail_times, exc=TransientError):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise exc("boom")
        return "ok"

    return fn, calls


def test_retries_transient_errors_until_success():
    fn, calls = flaky(2)
    retries = []
    assert with_retry(fn, attempts=3, sleep=lambda s: None, on_retry=lambda a, e: retries.append(a)) == "ok"
    assert calls["n"] == 3
    assert retries == [1, 2]


def test_gives_up_after_last_attempt():
    fn, calls = flaky(5)
    with pytest.raises(TransientError):
        with_retry(fn, attempts=3, sleep=lambda s: None)
    assert calls["n"] == 3


def test_does_not_retry_bugs():
    fn, calls = flaky(1, exc=ValueError)
    with pytest.raises(ValueError):
        with_retry(fn, attempts=3, sleep=lambda s: None)
    assert calls["n"] == 1


def test_backoff_grows_and_is_capped():
    fn, _ = flaky(4)
    delays = []
    with_retry(fn, attempts=5, base_delay=1.0, max_delay=3.0, sleep=delays.append)
    # jitter keeps each delay in [0.5, 1.0] x the nominal 1, 2, 3, 3
    for got, nominal in zip(delays, [1, 2, 3, 3]):
        assert 0.5 * nominal <= got <= nominal


def test_timeout_raises_node_timeout():
    with pytest.raises(NodeTimeout):
        call_with_timeout(lambda: time.sleep(0.5), timeout=0.05)


def test_timeout_none_runs_inline():
    assert call_with_timeout(lambda: 42, timeout=None) == 42
