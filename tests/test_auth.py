import base64
import stat

from nunchi_ears.auth import AuthThrottle, load_or_create_token


def test_token_is_created_with_128_bits_and_mode_0600(tmp_path):
    path = tmp_path / "cfg" / "token"

    token = load_or_create_token(path)

    assert len(base64.urlsafe_b64decode(token + "==")) == 16
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.read_text().strip() == token


def test_token_is_stable_across_runs(tmp_path):
    path = tmp_path / "token"

    assert load_or_create_token(path) == load_or_create_token(path)


def test_rotate_replaces_the_token(tmp_path):
    path = tmp_path / "token"
    first = load_or_create_token(path)

    second = load_or_create_token(path, rotate=True)

    assert second != first
    assert load_or_create_token(path) == second


def test_empty_token_file_is_regenerated_and_mode_repaired(tmp_path):
    path = tmp_path / "token"
    path.write_text("\n")
    path.chmod(0o644)

    token = load_or_create_token(path)

    assert len(token) >= 22
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_five_failures_do_not_lock_but_the_sixth_does():
    clock = FakeClock()
    throttle = AuthThrottle(clock=clock)

    for _ in range(5):
        throttle.record_failure()
    assert not throttle.locked()

    throttle.record_failure()
    assert throttle.locked()


def test_lock_lasts_one_minute():
    clock = FakeClock()
    throttle = AuthThrottle(clock=clock)
    for _ in range(6):
        throttle.record_failure()

    clock.now += 59.9
    assert throttle.locked()
    clock.now += 0.2
    assert not throttle.locked()


def test_failures_older_than_a_minute_are_forgotten():
    clock = FakeClock()
    throttle = AuthThrottle(clock=clock)
    for _ in range(5):
        throttle.record_failure()

    clock.now += 61
    throttle.record_failure()

    assert not throttle.locked()


def test_lock_ends_exactly_one_minute_later():
    clock = FakeClock()
    throttle = AuthThrottle(clock=clock)
    for _ in range(6):
        throttle.record_failure()

    clock.now += 60
    assert not throttle.locked()


def test_a_failure_exactly_a_minute_old_is_forgotten():
    clock = FakeClock()
    throttle = AuthThrottle(clock=clock)
    for _ in range(5):
        throttle.record_failure()

    clock.now += 60
    throttle.record_failure()

    assert not throttle.locked()


def test_missing_config_directories_are_created(tmp_path):
    path = tmp_path / "a" / "b" / "token"

    load_or_create_token(path)

    assert path.exists()
