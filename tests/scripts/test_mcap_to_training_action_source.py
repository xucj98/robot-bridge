"""Action-source handling in the mcap → training conversion.

Covers the two pieces that are easy to get subtly wrong: CDR decoding
of ``std_msgs/String`` and the step-signal alignment (a transition must
land on the exact frame, not be smeared by nearest-neighbor).
"""

import struct

from scripts.mcap_to_training import (
    ACTION_SOURCE_TOPIC,
    build_frame,
    decode_string,
    find_last_at_or_before,
)


def cdr_string(value: str) -> bytes:
    payload = value.encode() + b"\x00"
    return b"\x00\x01\x00\x00" + struct.pack("<I", len(payload)) + payload


def test_decode_string():
    assert decode_string(cdr_string("autonomous")) == "autonomous"
    assert decode_string(cdr_string("")) == ""
    assert decode_string(cdr_string("张三")) == "张三"


def test_find_last_at_or_before_is_a_step_signal():
    stream = [(1.0, "autonomous"), (2.0, "teleop")]

    assert find_last_at_or_before(stream, 0.9) is None      # before the first
    assert find_last_at_or_before(stream, 1.0)[1] == "autonomous"
    # nearest-neighbor would already report "teleop" here; a step signal
    # must not switch before the transition was published
    assert find_last_at_or_before(stream, 1.9)[1] == "autonomous"
    assert find_last_at_or_before(stream, 2.0)[1] == "teleop"
    assert find_last_at_or_before(stream, 99.0)[1] == "teleop"
    assert find_last_at_or_before([], 1.0) is None


def test_build_frame_action_source():
    streams = {ACTION_SOURCE_TOPIC: [(10.0, "autonomous"), (20.0, "teleop")]}

    assert build_frame(streams, 15.0, None)["action_source"] == "autonomous"
    assert build_frame(streams, 20.5, None)["action_source"] == "teleop"
    # before the first heartbeat, and for bags recorded before the topic
    # existed, the field must not guess
    assert build_frame(streams, 5.0, None)["action_source"] == "unknown"
    assert build_frame({}, 15.0, None)["action_source"] == "unknown"
