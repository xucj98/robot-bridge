#!/usr/bin/env python3
"""Verify data_parse_ros2 conversion logic by comparing mcap raw data to JSON output.

Reads an mcap.zstd bag file and the corresponding JSON file produced by
data_parse_ros2.py, then re-derives the JSON fields from the mcap using our
own conversion logic and compares them frame-by-frame.

Conversion logic verified:
  - position: end_pose.position (direct)
  - rotation: end_pose.orientation (quat) -> euler "xyz" (intrinsic)
  - joint_pos: arm joint_states.position (6) + gripper joint_states.position (1) = 7
  - joint_dev: arm joint_states.velocity (6) + gripper joint_states.velocity (1) = 7
  - joint_cur: arm joint_states.effort (6) + gripper joint_states.effort (1) = 7
  - gripper: gripper joint_states.position[0]
  - head_rotation: head joint_states.position (2-dim)
  - lifting_mechanism_position: lift joint_states.position[0]

Usage:
    python scripts/bench/data_parse.py \
        --mcap /path/to/episode/episode_0.mcap.zstd \
        --json /path/to/episode.json \
        --frames 50
"""

import argparse
import io
import json
import struct
import sys

import numpy as np
import zstandard
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation as Rot


# ---------------------------------------------------------------------------
# CDR decoders
# ---------------------------------------------------------------------------
def _align(off, base, n):
    """Align offset to n-byte boundary relative to CDR data start."""
    cdr_off = off - base
    if cdr_off % n:
        return off + (n - cdr_off % n)
    return off


def decode_pose_stamped(raw):
    off = 4  # CDR encapsulation header
    sec = struct.unpack_from("<i", raw, off)[0]; off += 4
    nanosec = struct.unpack_from("<I", raw, off)[0]; off += 4
    slen = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen  # skip frame_id
    off = _align(off, 4, 8)
    px, py, pz = struct.unpack_from("<ddd", raw, off); off += 24
    qx, qy, qz, qw = struct.unpack_from("<dddd", raw, off)
    ts = sec + nanosec / 1e9
    pos = np.array([px, py, pz], dtype=np.float64)
    quat = np.array([qx, qy, qz, qw], dtype=np.float64)  # xyzw
    return ts, pos, quat


def decode_joint_state(raw):
    off = 4
    sec = struct.unpack_from("<i", raw, off)[0]; off += 4
    nanosec = struct.unpack_from("<I", raw, off)[0]; off += 4
    slen = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen
    off = _align(off, 4, 4)
    ncount = struct.unpack_from("<I", raw, off)[0]; off += 4
    for _ in range(ncount):
        sl = struct.unpack_from("<I", raw, off)[0]; off += 4
        off += sl
        off = _align(off, 4, 4)
    pcount = struct.unpack_from("<I", raw, off)[0]; off += 4
    off = _align(off, 4, 8)
    positions = list(struct.unpack_from("<" + "d" * pcount, raw, off)); off += 8 * pcount
    vcount = struct.unpack_from("<I", raw, off)[0]; off += 4
    off = _align(off, 4, 8)
    velocities = list(struct.unpack_from("<" + "d" * vcount, raw, off)); off += 8 * vcount
    ecount = struct.unpack_from("<I", raw, off)[0]; off += 4
    off = _align(off, 4, 8)
    efforts = list(struct.unpack_from("<" + "d" * ecount, raw, off))
    ts = sec + nanosec / 1e9
    return ts, positions, velocities, efforts


# ---------------------------------------------------------------------------
# mcap reader: collect all messages indexed by topic
# ---------------------------------------------------------------------------


def decode_odometry(raw):
    """Decode nav_msgs/Odometry CDR message.

    Layout: header(stamp+frame_id) + child_frame_id + pose(position+orientation+covariance) + twist(linear+angular+covariance)
    Returns: (ts, position[3], orientation_quat[4], linear_vel[3], angular_vel[3])
    """
    off = 4  # CDR header
    sec = struct.unpack_from("<i", raw, off)[0]; off += 4
    nanosec = struct.unpack_from("<I", raw, off)[0]; off += 4
    ts = sec + nanosec / 1e9
    # frame_id string
    slen = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen
    # child_frame_id string
    off = _align(off, 4, 4)
    slen2 = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen2
    # pose.position (3x float64) — align to 8
    off = _align(off, 4, 8)
    px, py, pz = struct.unpack_from("<ddd", raw, off); off += 24
    # pose.orientation (4x float64)
    qx, qy, qz, qw = struct.unpack_from("<dddd", raw, off); off += 32
    # pose.covariance (36x float64) — skip
    off += 36 * 8
    # twist.linear (3x float64)
    vx, vy, vz = struct.unpack_from("<ddd", raw, off); off += 24
    # twist.angular (3x float64)
    wx, wy, wz = struct.unpack_from("<ddd", raw, off)
    return ts, [px, py, pz], [qx, qy, qz, qw], [vx, vy, vz], [wx, wy, wz]


def read_mcap(mcap_path):
    """Read mcap.zstd and return dict: topic -> list of (timestamp, decoded_msg).

    Uses mcap publish_time for alignment (not CDR header stamp, which may be 0
    for some topics like master_right_arm/end_pose).
    Also returns camera timestamps for frame alignment.
    """
    dctx = zstandard.ZstdDecompressor()
    with open(mcap_path, "rb") as f:
        data = dctx.decompressobj().decompress(f.read())

    reader = make_reader(io.BytesIO(data))

    streams = {}
    cam_ts = []
    for schema, channel, message in reader.iter_messages():
        topic = channel.topic
        if topic not in streams:
            streams[topic] = []
        # Use mcap publish_time for timestamp alignment
        ts = message.publish_time / 1e9
        if "JointState" in schema.name:
            _, pos, vel, eff = decode_joint_state(message.data)
            streams[topic].append((ts, {"position": pos, "velocity": vel, "effort": eff}))
        elif "PoseStamped" in schema.name:
            _, p, q = decode_pose_stamped(message.data)
            streams[topic].append((ts, {"position": p, "quat": q}))
        elif "CompressedImage" in schema.name:
            streams[topic].append((ts, None))
            if topic == "/camera_head_front/color/image_raw/compressed":
                # Use header stamp for camera (data_parse_ros2 uses header stamp as master clock)
                raw = message.data
                sec = struct.unpack_from("<i", raw, 4)[0]
                nanosec = struct.unpack_from("<I", raw, 8)[0]
                hdr_ts = sec + nanosec / 1e9
                cam_ts.append(hdr_ts)
        elif "Odometry" in schema.name:
            _, pos, quat, lin, ang = decode_odometry(message.data)
            streams[topic].append((ts, {"position": pos, "quat": quat, "linear": lin, "angular": ang}))
        # skip other types

    return streams, cam_ts


# ---------------------------------------------------------------------------
# Conversion logic (our implementation of data_parse_ros2)
# ---------------------------------------------------------------------------
def quat_to_euler_xyz(quat_xyzw):
    """Convert quaternion (xyzw) to euler angles using intrinsic xyz convention."""
    r = Rot.from_quat(quat_xyzw)
    return r.as_euler("xyz", degrees=False)


def find_nearest(stream, target_ts):
    """Find the message nearest to target_ts in a sorted stream."""
    if not stream:
        return None
    # Binary search
    lo, hi = 0, len(stream) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if stream[mid][0] < target_ts:
            lo = mid + 1
        else:
            hi = mid
    # Check lo-1
    best = lo
    if lo > 0:
        if abs(stream[lo - 1][0] - target_ts) < abs(stream[lo][0] - target_ts):
            best = lo - 1
    return stream[best]


def convert_frame(streams, frame_ts, odom_ref=None):
    """Convert mcap data at timestamp frame_ts to the JSON frame format.

    Uses nearest-neighbor for all fields (matches data_parse_ros2 behavior).

    Args:
        odom_ref: optional (position, rotation_euler) tuple for the first frame,
                  used to derive car_pose_odom as relative pose.
    """
    result = {}

    for arm in ["left", "right"]:
        for prefix, label in [("", "follow"), ("master_", "master")]:
            # End pose
            pose_topic = f"/{prefix}{arm}_arm/end_pose"
            if pose_topic in streams:
                entry = find_nearest(streams[pose_topic], frame_ts)
                if entry:
                    d = entry[1]
                    result[f"{label}_{arm}_position"] = d["position"].tolist()
                    result[f"{label}_{arm}_rotation"] = quat_to_euler_xyz(d["quat"]).tolist()

            # Joint states (arm + gripper)
            arm_topic = f"/{prefix}{arm}_arm/joint_states"
            grip_topic = f"/{prefix}{arm}_gripper/joint_states" if prefix else f"/{arm}_gripper/joint_states"
            arm_entry = find_nearest(streams.get(arm_topic, []), frame_ts)
            grip_entry = find_nearest(streams.get(grip_topic, []), frame_ts)

            if arm_entry and grip_entry:
                a, g = arm_entry[1], grip_entry[1]
                result[f"{label}_{arm}_joint_pos"] = a["position"] + g["position"]
                result[f"{label}_{arm}_joint_dev"] = a["velocity"] + g["velocity"]
                result[f"{label}_{arm}_joint_cur"] = a["effort"] + g["effort"]
                result[f"{label}_{arm}_gripper"] = g["position"][0]

    # Head: head_rotation = position (2-dim), head_pitch = [pos[0], vel[0], eff[0]], head_yaw = [pos[1], vel[1], eff[1]]
    head_topic = "/head/joint_states"
    head_entry = find_nearest(streams.get(head_topic, []), frame_ts)
    if head_entry:
        h = head_entry[1]
        result["head_rotation"] = h["position"]
        if len(h["position"]) >= 2 and len(h["velocity"]) >= 2 and len(h["effort"]) >= 2:
            result["head_pitch"] = [h["position"][0], h["velocity"][0], h["effort"][0]]
            result["head_yaw"] = [h["position"][1], h["velocity"][1], h["effort"][1]]

    # Lift
    lift_topic = "/lift/joint_states"
    lift_entry = find_nearest(streams.get(lift_topic, []), frame_ts)
    if lift_entry:
        result["lifting_mechanism_position"] = lift_entry[1]["position"][0]

    # Odom: car_pose_odom_position = pose.position, car_pose_odom_rotation = quat->euler xyz,
    #        velocity_decomposed_odom = [linear.x, linear.y, angular.z] (yaw rate)
    #        car_pose_odom = [delta_pos.x, delta_pos.y, delta_rot.z] relative to first frame
    odom_entry = find_nearest(streams.get("/odom", []), frame_ts)
    if odom_entry:
        d = odom_entry[1]
        result["car_pose_odom_position"] = d["position"]
        odom_rot = quat_to_euler_xyz(d["quat"]).tolist()
        result["car_pose_odom_rotation"] = odom_rot
        result["velocity_decomposed_odom"] = [d["linear"][0], d["linear"][1], d["angular"][2]]
        if odom_ref is not None:
            ref_pos, ref_rot = odom_ref
            result["car_pose_odom"] = [
                d["position"][0] - ref_pos[0],
                d["position"][1] - ref_pos[1],
                odom_rot[2] - ref_rot[2],
            ]

    return result


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def compare(mcap_path, json_path, num_frames):
    print(f"Loading mcap: {mcap_path}")
    streams, cam_ts = read_mcap(mcap_path)
    print(f"  Topics: {len(streams)}")
    for t in sorted(streams.keys()):
        print(f"    {t}: {len(streams[t])} messages")

    print(f"\nLoading json: {json_path}")
    with open(json_path) as f:
        jdata = json.load(f)
    total_frames = len(jdata["data"])
    n = min(num_frames, total_frames)
    print(f"  Total frames: {total_frames}, comparing first {n}")
    print(f"  Head camera frames: {len(cam_ts)}")

    # JSON frames are aligned to head camera timestamps
    if len(cam_ts) != total_frames:
        print(f"  WARNING: camera frames ({len(cam_ts)}) != json frames ({total_frames})")
    frame_timestamps = cam_ts[:n]

    # Compute odom reference (first frame) for car_pose_odom derivation
    odom_ref = None
    if cam_ts and streams.get("/odom"):
        first_entry = find_nearest(streams["/odom"], cam_ts[0])
        if first_entry:
            d = first_entry[1]
            odom_ref = (d["position"], quat_to_euler_xyz(d["quat"]).tolist())

    # Collect per-field errors
    errors = {}  # field -> list of squared errors
    mismatches = 0
    frame_mismatches = {}

    for i in range(n):
        json_frame = jdata["data"][i]
        frame_ts = frame_timestamps[i]

        converted = convert_frame(streams, frame_ts, odom_ref=odom_ref)

        for key, json_val in json_frame.items():
            if key not in converted:
                continue
            conv_val = converted[key]
            if isinstance(json_val, (int, float)) and isinstance(conv_val, (int, float)):
                diff = float(json_val) - float(conv_val)
                se = diff ** 2
                errors.setdefault(key, []).append(se)
                if abs(diff) > 0.001:
                    mismatches += 1
                    frame_mismatches.setdefault(key, []).append((i, json_val, conv_val))
            elif isinstance(json_val, list) and isinstance(conv_val, list):
                if len(json_val) == len(conv_val):
                    for j, (jv, cv) in enumerate(zip(json_val, conv_val)):
                        diff = float(jv) - float(cv)
                        se = diff ** 2
                        errors.setdefault(f"{key}[{j}]", []).append(se)
                        if abs(diff) > 0.001:
                            mismatches += 1
                            frame_mismatches.setdefault(f"{key}[{j}]", []).append((i, jv, cv))
                else:
                    print(f"  Frame {i}, {key}: length mismatch json={len(json_val)} mcap={len(conv_val)}")

    # Report
    print(f"\n{'='*80}")
    print(f"COMPARISON RESULTS ({n} frames)")
    print(f"{'='*80}")
    print(f"  Total mismatches (>0.001): {mismatches}")
    print()

    # Check for unverified JSON fields (present in JSON but not produced by convert_frame)
    if n > 0:
        json_keys = set(jdata["data"][0].keys())
        converted_keys = set(convert_frame(streams, frame_timestamps[0], odom_ref=odom_ref).keys())
        unverified = json_keys - converted_keys
        if unverified:
            print(f"  WARNING: {len(unverified)} JSON field(s) not verified (absent from converted output):")
            for k in sorted(unverified):
                print(f"    {k}")
            print()

    print(f"  {'Field':<45s} {'MSE':>12s} {'Max Err':>12s} {'Match':>6s}")
    print(f"  {'-'*45} {'-'*12} {'-'*12} {'-'*6}")

    all_match = True
    for key in sorted(errors.keys()):
        ses = np.array(errors[key])
        mse = np.mean(ses)
        max_err = np.sqrt(np.max(ses))
        match = max_err < 0.001
        if not match:
            all_match = False
        print(f"  {key:<45s} {mse:12.2e} {max_err:12.6f} {'✓' if match else '✗':>6s}")

    print(f"\n  Overall: {'ALL MATCH ✓' if all_match else 'MISMATCHES FOUND ✗'}")

    # Show first few mismatches if any
    if frame_mismatches:
        print(f"\n  First mismatches (up to 5 per field):")
        for key in sorted(frame_mismatches.keys())[:10]:
            print(f"    {key}:")
            for (frame_i, jv, cv) in frame_mismatches[key][:5]:
                print(f"      frame {frame_i}: json={jv:.6f} mcap={cv:.6f} diff={jv-cv:.6f}")

    return all_match


def main():
    p = argparse.ArgumentParser(description="Verify data_parse_ros2 conversion logic")
    p.add_argument("--mcap", required=True, help="Path to .mcap.zstd file")
    p.add_argument("--json", required=True, help="Path to .json file")
    p.add_argument("--frames", type=int, default=50, help="Number of frames to compare")
    args = p.parse_args()

    ok = compare(args.mcap, args.json, args.frames)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
