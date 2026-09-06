from robot_bridge.robot.controllers.x1pro.controller import X1ProController


def test_legacy_lift_head_command_maps_to_generic_pose():
    controller = X1ProController.__new__(X1ProController)
    calls = []

    def set_robot_pose(lift, head_yaw, head_pitch):
        calls.append((lift, head_yaw, head_pitch))
        return {"lift": lift, "head_yaw": head_yaw, "head_pitch": head_pitch}

    controller.set_robot_pose = set_robot_pose
    response = controller.handle_set_lift_head_pose({
        "cmd": "set_lift_head_pose",
        "lift_position_m": 0.78,
        "head_pitch_rad": -0.02,
        "head_yaw_rad": 0.1,
    })

    assert calls == [(0.78, 0.1, -0.02)]
    assert response == {
        "status": "ok",
        "applied": {
            "lift_position_m": 0.78,
            "head_pitch_rad": -0.02,
            "head_yaw_rad": 0.1,
        },
    }
