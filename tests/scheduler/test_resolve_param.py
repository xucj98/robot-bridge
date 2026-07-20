"""resolve_param precedence: CLI override > metadata > config yaml.

Model-structure params: checkpoint metadata is the source of truth, so
it beats a possibly-stale yaml value; an explicit --overrides value is
the operator's one-off intent and beats everything.
"""

import pytest

from robot_bridge.scheduler.base import SchedulerBase


def make_scheduler(meta, cli=()):
    s = object.__new__(SchedulerBase)  # no __init__: skip transport connects
    s._policy_meta = meta
    s._cli_overrides = frozenset(cli)
    return s


def test_cli_override_beats_metadata():
    s = make_scheduler({"policy_hz": 15.0}, cli={"policy_hz"})
    assert s.resolve_param("policy_hz", 20.0) == 20.0


def test_metadata_beats_yaml():
    s = make_scheduler({"policy_hz": 15.0})
    assert s.resolve_param("policy_hz", 20.0) == 15.0


def test_yaml_when_no_metadata():
    s = make_scheduler({})
    assert s.resolve_param("state_step", 2) == 2


def test_missing_everywhere_raises():
    # no fallback default: a guessed model-structure param would
    # silently mis-shape the model input
    s = make_scheduler({})
    with pytest.raises(ValueError):
        s.resolve_param("x", None)


def test_cli_key_without_value_falls_through():
    # key marked as CLI-overridden but value None (not actually given):
    # normal chain applies
    s = make_scheduler({"policy_hz": 15.0}, cli={"policy_hz"})
    assert s.resolve_param("policy_hz", None) == 15.0
