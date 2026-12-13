import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_bridge.robot.controllers.table1000.clock import CommandClock
from robot_bridge.robot.controllers.table1000.frames import (
    GAP_PER_RADIAN,
    gripper_gap,
    sdk_state,
    tcp_delta,
)
from robot_bridge.robot.controllers.table1000.task import CATEGORIES, DRAWER_ORDERS


def test_lockstep_preserves_future_actions_and_fixed_latency():
    clock = CommandClock(.004, 100, 0, 100)
    samples = []

    def step(command):
        samples.append(command)
        return True

    clock.enqueue([1, 2, 3, 4, 5])
    assert clock.time == 0
    clock.advance(2, step)
    assert clock.time == pytest.approx(.032)
    assert clock.commands.lookup_nearest(clock.time + .01)[1] == 4
    assert clock.commands.lookup_nearest(clock.time + 60)[1] == 5
    clock.inference_pending = True
    expected_tail = clock.finish_inference(step)
    assert not clock.inference_pending
    assert clock.time == pytest.approx(.052)
    clock.enqueue([6], anchor=expected_tail)
    clock.advance(0, step)
    assert clock.time == pytest.approx(.060)
    assert samples == [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6]


def test_zero_latency_and_terminal_callback_stop_the_clock():
    clock = CommandClock(.004, 100, 0, 20)
    clock.enqueue([1, 2])
    clock.advance(0, lambda _: True)
    duration = clock.time
    assert duration == pytest.approx(.020)
    assert clock.finish_inference(lambda _: pytest.fail("zero-latency inference advanced physics")) == duration
    clock.enqueue([3, 4])
    clock.advance(0, lambda _: False)
    assert clock.time == pytest.approx(.024)


def test_cut_preserves_executed_history_and_holds_last_command():
    clock = CommandClock(.004, 100, 0, 20)
    clock.enqueue([1, 2, 3])
    clock.advance(2, lambda _: True)
    assert clock.clear() == 2
    assert clock.target == 1
    assert clock.commands.lookup_nearest(60)[1] == 1
    assert not clock.pending


def test_pose_round_trip_in_rotated_scene_with_tcp_offset():
    world_zero = np.eye(4)
    world_zero[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    world_zero[:3, 3] = (.5, -.4, .8)
    link_to_tcp = np.eye(4)
    link_to_tcp[0, 3] = .145
    target_in_sdk = np.eye(4)
    target_in_sdk[:3, 3] = (.1, .2, -.3)
    target_in_sdk[:3, :3] = Rotation.from_euler("xyz", (.2, -.5, .1)).as_matrix()
    world_link = world_zero @ target_in_sdk
    goal = sdk_state(world_zero, world_link, 2 * GAP_PER_RADIAN)
    np.testing.assert_allclose(goal, [.1, .2, -.3, .2, -.5, .1, 2])
    current_tcp = world_zero @ link_to_tcp
    delta = tcp_delta(goal, world_zero, link_to_tcp, current_tcp)
    np.testing.assert_allclose(delta[:3] + current_tcp[:3, 3], (world_link @ link_to_tcp)[:3, 3])
    np.testing.assert_allclose(
        Rotation.from_rotvec(delta[3:]).as_matrix() @ current_tcp[:3, :3], world_link[:3, :3], atol=1e-12
    )


def test_gripper_uses_x1pro_motor_radians_and_command_limits():
    assert gripper_gap(-1, .0975) == 0
    assert gripper_gap(2, .0975) == pytest.approx(.03410776)
    assert gripper_gap(7, .0975) == .0975
    assert gripper_gap(4, .060) == .060


def test_gripper_full_open_round_trips_in_simulator_units():
    gap = gripper_gap(5.717, max_gap=.0975)
    assert gap == pytest.approx(.0975, abs=1e-5)
    pose = np.eye(4)
    assert sdk_state(pose, pose, gap)[6] == pytest.approx(5.717, abs=0.001)


@pytest.mark.parametrize("order", DRAWER_ORDERS)
def test_drawer_order_assigns_each_stationery_item_once(order):
    items = [item for category in order for item in CATEGORIES[category]]
    assert len(items) == len(set(items)) == 11


def test_robot_websocket_dispatches_on_the_owner_thread():
    from threading import Thread, get_ident

    from robot_bridge.robot.controllers.base import RobotControllerBase
    from robot_bridge.robot.controllers.table1000.owner import OwnerThread
    from robot_bridge.robot.server import create_robot_server
    from robot_bridge.transport import WebSocketClient

    owner = OwnerThread()

    class Controller(RobotControllerBase):
        def serve(self, serve, stop):
            owner.serve(serve, stop)

        def dispatch_request(self, handler, request):
            return owner.call(handler, request)

        def handle_thread(self, request):
            return {"thread": get_ident()}

    server = create_robot_server(Controller(), host="127.0.0.1", port=20049)
    result = []

    def query():
        try:
            client = WebSocketClient("ws://127.0.0.1:20049", timeout=5)
            try:
                result.append(client.call({"cmd": "thread"}))
            finally:
                client.close()
        finally:
            server.shutdown()

    worker = Thread(target=query)
    worker.start()
    server.serve_forever()
    worker.join()
    assert result == [{"status": "ok", "thread": get_ident()}]
