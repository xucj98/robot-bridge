"""CPU coverage for Memory v1 offline replay targets and metrics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from openpi_client.memory_config import EpisodeMemoryData, load_memory_config
from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler


def _memory_config(*, layout: str, fields: tuple[str, ...] = ("phase",)) -> dict:
    values = ["unknown", "one", "two", "three"]
    target_layout = "action_rows" if layout == "full" else "query"
    target = {
        name: {
            "anchor": "query",
            "offset": 1 if layout == "full" else 0,
            "stride": 1 if layout == "full" else 0,
            **(
                {
                    "validity": {
                        "kind": "all_in_bounds",
                        "times": [{"anchor": "query", "offset": 1, "stride": 1}],
                    }
                }
                if layout == "full"
                else {}
            ),
        }
        for name in fields
    }
    return {
        "schema_version": 1,
        "id": f"offline_{layout}_{'_'.join(fields)}",
        "memory": [
            {
                "name": name,
                "domain": {"kind": "categorical", "values": values},
                "initial": "unknown",
                "reference": {"kind": "series", "key": name},
            }
            for name in fields
        ],
        "protocol": {
            "lags": {},
            "input": {
                "train": {
                    name: {
                        "source": "reference",
                        "time": {"anchor": "query", "offset": 0, "stride": 0},
                        "mask": {"kind": "none"},
                    }
                    for name in fields
                },
                "infer": {name: {"source": "cache"} for name in fields},
            },
            "target": {"layout": target_layout, "fields": target},
            "representation": {
                "kind": "joint_dense" if layout == "full" else "serial_token",
                "encoding": {name: "one_hot" if layout == "full" else "token" for name in fields},
                "robot_dim": 14,
                "padded_dim": 32,
                "normalization": "model_config",
                "loss": {"kind": "joint_action" if layout == "full" else "cross_entropy", "weight": 1.0},
                **(
                    {}
                    if layout == "full"
                    else {"current_condition": {"train": "reference", "infer": "selected"}}
                ),
            },
            "action": {
                "horizon": 4,
                "robot_target": {
                    "key": "robot_action_target",
                    "time": {"anchor": "query", "offset": 0, "stride": 1},
                },
                "boundary": {"kind": "preserve"},
                "tail": "clamp",
            },
            "execution": {"rows": 4, "completion": "synchronous_rows"},
            "feedback": {
                "decoders": {},
                "updates": {
                    name: {
                        "source": "selected",
                        "event": "chunk_completed" if layout == "full" else "query_selected",
                        "row": {"kind": "last_executed"} if layout == "full" else {"kind": "query"},
                        "frequency": "every",
                    }
                    for name in fields
                },
                "reset": "episode_started",
            },
        },
    }


def _frame(value: float) -> dict:
    return {
        "follow_left_position": [value, value, value],
        "follow_left_rotation": [0, 0, 0],
        "follow_left_gripper": value,
        "follow_right_position": [value, value, value],
        "follow_right_rotation": [0, 0, 0],
        "follow_right_gripper": value,
        "master_left_position": [value, value, value],
        "master_left_rotation": [0, 0, 0],
        "master_left_gripper": value,
        "master_right_position": [value, value, value],
        "master_right_rotation": [0, 0, 0],
        "master_right_gripper": value,
    }


@pytest.fixture
def offline_input(tmp_path: Path) -> tuple[Path, Path, dict]:
    cv2 = pytest.importorskip("cv2")
    root = tmp_path / "raw"
    episode = root / "ep_0001"
    episode.mkdir(parents=True)
    frames = [_frame(float(index)) for index in range(18)]
    (episode / "ep_0001.json").write_text(json.dumps({"fps": 30.0, "data": frames}), encoding="utf-8")
    for camera in ("left", "face", "right"):
        writer = cv2.VideoWriter(
            str(episode / f"{camera}Img.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (16, 16),
        )
        for index in range(18):
            writer.write(np.full((16, 16, 3), index, dtype=np.uint8))
        writer.release()

    selected = list(range(0, 18, 2))
    values = ["unknown", "one", "two", "three", "one", "two", "three", "one", "two"]
    episode_memory = {
        "source_episode_path": str(episode),
        "video_source_frame_indices": selected,
        "memory": {
            "time_alignment": {
                "source_frame_indices": selected[:-1],
                "action_source_frame_indices": selected[1:],
                "target_fps": 15.0,
            },
            "series": {
                "phase": values,
                "mode": list(reversed(values)),
                "robot_action_target": [[1000.0 + index] * 14 for index in range(len(selected))],
            },
            "availability": {
                "phase": [True, True, False, True, True, True, True, True, True],
                "mode": [True] * len(selected),
            },
        },
    }
    sidecar = tmp_path / "sidecar.json"
    sidecar.write_text(json.dumps({"episodes": [episode_memory]}), encoding="utf-8")
    return root, sidecar, episode_memory


def _sample(config: dict, episode_memory: dict, query: int):
    memory = episode_memory["memory"]
    referenced = {field["reference"]["key"] for field in config["memory"]}
    return load_memory_config(config).make_training_sample(
        EpisodeMemoryData(
            series=memory["series"],
            availability={key: value for key, value in memory["availability"].items() if key in referenced},
        ),
        query,
        np.random.default_rng(0),
    )


def _run_controller(tmp_path: Path, raw_root: Path, sidecar: Path, episode_memory: dict, config: dict):
    output = tmp_path / "result"
    controller = X2RobotOfflineController(
        {
            "dataset_dir": str(raw_root),
            "output_dir": str(output),
            "memory_sidecar": str(sidecar),
            "master_source": "last_infer",
            "phase_source": "last_infer",
        }
    )
    try:
        assert controller.handle_configure({"control_hz": 15.0, "memory_config": config})["status"] == "ok"
        for query in (0, 4):
            observation = controller.get_obs()
            assert observation["offline_target_index"] == query
            sample = _sample(config, episode_memory, query)
            prediction = sample.target_ids
            controller.execute(
                {
                    "arms": sample.robot_targets[:4],
                    "memory_prediction_ids": prediction,
                    "memory_query_target_index": query,
                    "memory_model_rows": np.arange(4, dtype=np.int64),
                },
                blocking=True,
            )
        assert controller.get_obs()["offline_dataset_status"] == "dataset_done"
    finally:
        controller.shutdown()
    return np.load(output / "ep_0001.npz"), json.loads((output / "metrics.json").read_text(encoding="utf-8"))


def test_full_multi_field_uses_training_targets_masks_and_canonical_action(
    tmp_path: Path, offline_input
) -> None:
    raw_root, sidecar, episode_memory = offline_input
    output, metrics = _run_controller(
        tmp_path,
        raw_root,
        sidecar,
        episode_memory,
        _memory_config(layout="full", fields=("phase", "mode")),
    )

    assert output["memory_prediction"].shape == (8, 2)
    assert output["memory_valid"].shape == (8, 2)
    assert not output["memory_valid"][1, 0]
    assert output["memory_valid"][:, 1].all()
    np.testing.assert_array_equal(output["action_query_target_indices"], [0, 0, 0, 0, 4, 4, 4, 4])
    np.testing.assert_array_equal(output["action_model_row_indices"], [0, 1, 2, 3, 0, 1, 2, 3])
    np.testing.assert_allclose(output["action_gt"][0], [1000.0] * 14)
    assert output["action_execution_source_indices"][0] == 2
    episode = metrics["episodes"][0]
    assert episode["action_supervision_mae"] == 0.0
    assert episode["phase_samples"] == 7
    assert episode["phase_accuracy"] == 1.0
    assert episode["mode_samples"] == 8
    assert episode["mode_accuracy"] == 1.0


def test_serial_scores_one_current_query_target_per_drained_chunk(tmp_path: Path, offline_input) -> None:
    raw_root, sidecar, episode_memory = offline_input
    config = _memory_config(layout="serial")
    output, metrics = _run_controller(tmp_path, raw_root, sidecar, episode_memory, config)

    np.testing.assert_array_equal(output["memory_query_target_indices"], [0, 4])
    np.testing.assert_array_equal(output["memory_model_row_indices"], [0, 0])
    expected = np.stack([_sample(config, episode_memory, query).target_ids[0] for query in (0, 4)])
    np.testing.assert_array_equal(output["memory_gt"], expected)
    assert metrics["episodes"][0]["phase_samples"] == 2
    assert metrics["episodes"][0]["phase_accuracy"] == 1.0


def test_scheduler_forwards_schema_once_and_keeps_evaluation_payload_out_of_policy_input(monkeypatch) -> None:
    config = _memory_config(layout="full")
    metadata = {
        "mode": "s2m",
        "state_history_size": 0,
        "state_future_size": 0,
        "state_step": 1,
        "slave_state_dim": 14,
        "action_dim": 14,
        "action_horizon": 4,
        "model_action_dim": 32,
        "policy_hz": 15.0,
        "memory_config": config,
    }
    calls = {"policy": [], "robot": []}

    class Client:
        def __init__(self, kind):
            self.kind = kind

        def call(self, request):
            calls[self.kind].append(request)
            if request["cmd"] == "get_metadata":
                if self.kind == "policy":
                    return {"status": "ok", "metadata": metadata}
                return {
                    "status": "ok",
                    "metadata": {
                        "capabilities": {
                            "execution_progress": {
                                "observation": "execution_progress",
                                "completed": "completed",
                                "queued": "queued",
                                "unit": "policy_rows",
                            }
                        }
                    },
                }
            return {"status": "ok"}

    policy, robot = Client("policy"), Client("robot")
    monkeypatch.setattr(
        "robot_bridge.scheduler.base.WebSocketClient",
        lambda *, url: policy if url == "ws://policy" else robot,
    )
    scheduler = OpenPiOfflineScheduler(
        "ws://policy",
        "ws://robot",
        master_source="last_infer",
        phase_source="last_infer",
        move_steps=1,
    )
    configure = next(request for request in calls["robot"] if request["cmd"] == "configure")
    assert configure["memory_config"] is config
    observation = {
        "slave_state": np.zeros((1, 14), dtype=np.float32),
        "images": {
            "left_wrist_view": [np.zeros((2, 2, 3), dtype=np.uint8)],
            "face_view": [np.zeros((2, 2, 3), dtype=np.uint8)],
            "right_wrist_view": [np.zeros((2, 2, 3), dtype=np.uint8)],
        },
        "execution_progress": {"completed": 0, "queued": 0},
        "offline_target_index": 0,
        "offline_source_index": 0,
    }
    policy_input = scheduler.build_policy_obs(observation)
    assert "memory_input_ids" in policy_input
    assert not any("target" in key or "gt" in key for key in policy_input)
    payload = scheduler.build_act_request(
        {
            "actions": np.zeros((4, 14), dtype=np.float32),
            "memory_prediction_ids": np.asarray([[1], [2], [3], [1]], dtype=np.int32),
        },
        observation,
    )["actions"]
    np.testing.assert_array_equal(payload["memory_prediction_ids"], [[1], [2], [3], [1]])
    np.testing.assert_array_equal(payload["memory_model_rows"], [0, 1, 2, 3])
    assert payload["memory_query_target_index"] == 0


def test_manifest_preflight_accepts_openpi_root_and_missing_future_checkpoints(
    tmp_path: Path, offline_input
) -> None:
    raw_root, sidecar, _episode_memory = offline_input
    manifest = {
        "offline_replay": {
            "dataset": {"target_fps": 15, "horizon": 4, "query_stride": 4, "execution_rows": 4},
            "controller": {"memory_sidecar": {"root": "OpenPI", "path": "sidecar.json"}},
            "expected_policy_metadata": {"policy_hz": 15, "action_horizon": 4, "query_stride": 4},
            "episodes": [{"episode_index": 0, "name": "ep_0001", "query_count": 8}],
            "models": ["future"],
        },
        "checkpoints": [{"id": "future", "root": "OpenPI", "path": "checkpoints/future/20000"}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "sidecar.json").write_bytes(sidecar.read_bytes())
    module_path = Path(__file__).parents[3] / "scripts" / "launch" / "drawer_offline.py"
    spec = importlib.util.spec_from_file_location("drawer_offline_test_module", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    replay_name, replay = module._select_replay(manifest)
    preflight, _checkpoints, _sidecar = module._preflight(
        manifest,
        manifest_path,
        replay_name,
        replay,
        raw_root,
        {"OpenPI": tmp_path},
        require_checkpoints=False,
    )
    assert preflight["checkpoints"] == [
        {"id": "future", "path": str(tmp_path / "checkpoints/future/20000"), "ready": False}
    ]
    assert preflight["episodes"][0]["query_count"] == 8


def test_metric_aggregation_sums_counts_and_weights_accuracy_by_the_matching_count(tmp_path: Path) -> None:
    controller = object.__new__(X2RobotOfflineController)
    controller._master_source = "last_infer"
    controller._phase_source = "last_infer"
    controller._memory_v1_evaluation = None
    controller._output_dir = tmp_path
    controller._episode_metrics = [
        {
            "episode": "a",
            "frames": 10,
            "robot_mae": 1.0,
            "phase_samples": 2,
            "phase_accuracy": 0.5,
            "phase_transition_count": 1,
            "phase_transition_accuracy": 0.0,
        },
        {
            "episode": "b",
            "frames": 40,
            "robot_mae": 3.0,
            "phase_samples": 8,
            "phase_accuracy": 1.0,
            "phase_transition_count": 3,
            "phase_transition_accuracy": 1.0,
        },
    ]
    controller._write_metrics()
    aggregate = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))["aggregate"]
    assert aggregate["phase_samples"] == 10
    assert aggregate["phase_transition_count"] == 4
    assert aggregate["phase_accuracy"] == pytest.approx(0.9)
    assert aggregate["phase_transition_accuracy"] == pytest.approx(0.75)
    assert aggregate["robot_mae"] == pytest.approx(2.6)


@pytest.mark.parametrize('layout', ['full', 'serial'])
def test_memory_full_episode_over_real_websocket(tmp_path, offline_input, layout):
    """Exercise codec/server/handle_execute, tail drain and next-episode reset."""
    import copy
    import shutil
    import socket
    import threading
    from contextlib import ExitStack
    from robot_bridge.policy.server import create_policy_server
    from robot_bridge.robot.server import create_robot_server
    from robot_bridge.transport.websocket import WebSocketClient

    raw, sidecar, entry = offline_input
    second = raw / 'ep_0002'
    shutil.copytree(raw / 'ep_0001', second)
    (second / 'ep_0001.json').rename(second / 'ep_0002.json')
    entry2 = copy.deepcopy(entry)
    entry2['source_episode_path'] = str(second)
    sidecar.write_text(json.dumps({'episodes': [entry, entry2]}))
    config = _memory_config(layout=layout)
    config['protocol']['execution']['rows'] = 3  # 8 executed rows: 3+3+2, then reset.
    output = tmp_path / 'rpc-output'
    received = []

    class Controller(X2RobotOfflineController):
        def execute(self, actions, blocking=False):
            result = super().execute(actions, blocking)
            received.append(copy.deepcopy(actions))
            return result

    class Policy:
        calls = 0
        resets = 0
        query = 0
        previous = 0

        def get_metadata(self):
            return {'mode': 's2m', 'state_history_size': 0, 'state_future_size': 0,
                    'state_step': 1, 'slave_state_dim': 14, 'action_dim': 14,
                    'action_horizon': 4, 'model_action_dim': 32, 'policy_hz': 15,
                    'memory_config': config}

        def reset(self):
            self.resets += 1
            self.query = 0
            self.previous = 0

        def infer(self, observation):
            assert not any('target' in key or 'gt' in key for key in observation)
            np.testing.assert_array_equal(observation['memory_input_ids'], [self.previous])
            rows = 4 if layout == 'full' else 1
            ids = ((self.query + np.arange(rows)) % 3 + 1).astype(np.int32)[:, None]
            self.previous = int(ids[2 if layout == 'full' else 0, 0])
            actions = np.repeat((1000 + self.query + np.arange(4))[:, None], 14, axis=1)
            self.query += 3
            self.calls += 1
            return {'actions': actions.astype(np.float32), 'memory_prediction_ids': ids}

    controller = Controller({'dataset_dir': str(raw), 'output_dir': str(output), 'memory_sidecar': str(sidecar)})
    backend = Policy()
    with ExitStack() as stack:
        # Reserve two distinct available local ports until both have been chosen.
        sockets = [socket.socket(), socket.socket()]
        for sock in sockets:
            sock.bind(('127.0.0.1', 0))
        robot_port, policy_port = [sock.getsockname()[1] for sock in sockets]
        for sock in sockets:
            sock.close()
        for server in (create_robot_server(controller, host='127.0.0.1', port=robot_port),
                       create_policy_server(backend, host='127.0.0.1', port=policy_port)):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join, 5)
            stack.callback(server.shutdown)
        stack.callback(controller.shutdown)
        scheduler = OpenPiOfflineScheduler(f'ws://127.0.0.1:{policy_port}', f'ws://127.0.0.1:{robot_port}',
                                          master_source='last_infer', phase_source='last_infer')
        stack.callback(scheduler._shutdown)
        client = WebSocketClient(url=f'ws://127.0.0.1:{robot_port}')
        stack.callback(client.close)
        valid = {
            'arms': np.zeros((3, 14), dtype=np.float64),
            'memory_prediction_ids': np.ones((4 if layout == 'full' else 1, 1), dtype=np.int32),
            'memory_model_rows': np.arange(3, dtype=np.int64),
            'memory_query_target_index': 0,
        }
        for field, value, message in (
            ('memory_prediction_ids', valid['memory_prediction_ids'].astype(np.float32) + 0.5,
             'prediction IDs must be integers'),
            ('memory_model_rows', np.arange(3, dtype=np.float32) + 0.5,
             'model rows must be one integer per action'),
            ('memory_query_target_index', 0.5, 'query target index must be an integer'),
            ('memory_query_target_index', np.asarray(0, dtype=np.float32),
             'query target index must be an integer'),
        ):
            response = client.call({'cmd': 'execute', 'actions': {**valid, field: value}})
            assert response['status'] == 'error'
            assert message in response['message']
            assert controller.is_idle()
            assert controller._current_frame == 0
        assert not received
        for _ in range(7):
            status = scheduler.run_iteration()
            if status == 'stop':
                break
            assert status == 'ok'
        assert status == 'stop'
        assert backend.calls == 6
        assert backend.resets == 2
        assert controller.is_idle()

        assert len(received) == 6
        for index, payload in enumerate(received):
            assert payload['arms'].dtype == np.float32
            assert payload['memory_prediction_ids'].dtype == np.int32
            assert payload['memory_model_rows'].dtype == np.int64
            assert isinstance(payload['memory_query_target_index'], int)
            assert payload['memory_query_target_index'] == (index % 3) * 3

    metrics = json.loads((output / 'metrics.json').read_text())
    assert len(metrics['episodes']) == 2
    for name in ('ep_0001', 'ep_0002'):
        with np.load(output / f'{name}.npz') as result:
            np.testing.assert_array_equal(result['action_execution_target_indices'], np.arange(1, 9))
            np.testing.assert_array_equal(result['action_query_target_indices'], [0, 0, 0, 3, 3, 3, 6, 6])
            np.testing.assert_allclose(result['actions'], result['action_gt'])
            queries = [0, 0, 0, 3, 3, 3, 6, 6] if layout == 'full' else [0, 3, 6]
            rows = [0, 1, 2, 0, 1, 2, 0, 1] if layout == 'full' else [0, 0, 0]
            np.testing.assert_array_equal(
                result['memory_prediction'],
                [[(query + row) % 3 + 1] for query, row in zip(queries, rows)],
            )
            samples = [_sample(config, entry, query) for query in queries]
            np.testing.assert_array_equal(result['memory_gt'], [s.target_ids[row] for s, row in zip(samples, rows)])
            np.testing.assert_array_equal(result['memory_valid'], [s.target_mask[row] for s, row in zip(samples, rows)])
            metric = next(m for m in metrics['episodes'] if m['episode'] == name)
            valid = result['memory_valid'][:, 0]
            correct = result['memory_prediction'][:, 0] == result['memory_gt'][:, 0]
            assert metric['phase_samples'] == int(valid.sum())
            assert metric['phase_accuracy'] == pytest.approx(correct[valid].mean())
    assert all(m['frames'] == 8 and m['action_supervision_mae'] == 0 for m in metrics['episodes'])
