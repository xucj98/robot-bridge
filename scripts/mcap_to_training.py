#!/usr/bin/env python3
"""Convert ROS2 mcap bag to training data format (JSON + MP4).

Reads an mcap bag file recorded from the X1 Pro robot and produces:
  - data.json: per-frame sensor data aligned to head camera timestamps
  - faceImg.mp4, leftImg.mp4, rightImg.mp4: H264 video files

Topic mapping (16 topics):
  State (always present):
    /left_arm/end_pose                          -> follow_left_position/rotation
    /right_arm/end_pose                         -> follow_right_position/rotation
    /left_gripper/joint_states                  -> follow_left_gripper + joint data
    /right_gripper/joint_states                 -> follow_right_gripper + joint data
    /left_arm/joint_states                      -> follow_left_joint_*
    /right_arm/joint_states                     -> follow_right_joint_*
    /head/joint_states                          -> head_rotation/pitch/yaw
    /lift/joint_states                          -> lifting_mechanism_position
    /odom                                       -> car_pose_odom_*
    /camera_head_front/color/image_raw/compressed -> faceImg.mp4 (master clock)
    /camera1/usb_cam1/image_raw/image_compressed  -> leftImg.mp4
    /camera3/usb_cam3/image_raw/image_compressed  -> rightImg.mp4

  Master cmd (only present during motion):
    /left_arm_cartesian_controller/pose_cmd     -> master_left_position/rotation
    /right_arm_cartesian_controller/pose_cmd    -> master_right_position/rotation
    /left_gripper_controller/commands           -> master_left_gripper
    /right_gripper_controller/commands          -> master_right_gripper

  Provenance:
    /robot_bridge/action_source                 -> action_source

Time alignment:
  - Master clock = head camera header stamp
  - All other topics aligned via nearest-neighbor on mcap publish_time
  - action_source is a step signal: last value at or before the frame
    (nearest-neighbor would smear the transition by half a heartbeat)
  - JSON frames = head camera message count (1:1 with MP4 frames)

Usage:
    python scripts/mcap_to_training.py \
        --mcap /path/to/bag/episode_0.mcap \
        --output-dir /path/to/episode_output \
        [--fps 30]
"""

import argparse
import io
import json
import logging
import os
import struct
import subprocess
import sys

import numpy as np
from mcap.reader import make_reader
from robot_bridge.robot.controllers.x1pro.source_publisher import ACTION_SOURCE_TOPIC
from robot_bridge.utils.logging import configure_logging
from scipy.spatial.transform import Rotation as R

configure_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CDR decoders
# ---------------------------------------------------------------------------

def _align(off, base, n):
    cdr_off = off - base
    if cdr_off % n:
        return off + (n - cdr_off % n)
    return off


def decode_pose_stamped(raw):
    off = 4
    sec = struct.unpack_from("<i", raw, off)[0]; off += 4
    nanosec = struct.unpack_from("<I", raw, off)[0]; off += 4
    ts = sec + nanosec / 1e9
    slen = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen
    off = _align(off, 4, 8)
    px, py, pz = struct.unpack_from("<ddd", raw, off); off += 24
    qx, qy, qz, qw = struct.unpack_from("<dddd", raw, off)
    return ts, np.array([px, py, pz]), np.array([qx, qy, qz, qw])


def decode_joint_state(raw):
    off = 4
    sec = struct.unpack_from("<i", raw, off)[0]; off += 4
    nanosec = struct.unpack_from("<I", raw, off)[0]; off += 4
    ts = sec + nanosec / 1e9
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
    return ts, positions, velocities, efforts


def decode_odometry(raw):
    off = 4
    sec = struct.unpack_from("<i", raw, off)[0]; off += 4
    nanosec = struct.unpack_from("<I", raw, off)[0]; off += 4
    ts = sec + nanosec / 1e9
    slen = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen
    off = _align(off, 4, 4)
    slen2 = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen2
    off = _align(off, 4, 8)
    px, py, pz = struct.unpack_from("<ddd", raw, off); off += 24
    qx, qy, qz, qw = struct.unpack_from("<dddd", raw, off); off += 32
    off += 36 * 8
    vx, vy, vz = struct.unpack_from("<ddd", raw, off); off += 24
    wx, wy, wz = struct.unpack_from("<ddd", raw, off)
    return ts, [px, py, pz], [qx, qy, qz, qw], [vx, vy, vz], [wx, wy, wz]


def decode_float64_multi_array(raw):
    """Decode std_msgs/Float64MultiArray CDR message.

    Layout: layout(dim_count, dim[], stride) + data[]
    """
    off = 4
    # layout.dim (sequence)
    dim_count = struct.unpack_from("<I", raw, off)[0]; off += 4
    off = _align(off, 4, 8) if dim_count > 0 else off
    for _ in range(dim_count):
        # Dim: label(string) + size(uint32) + stride(uint32)
        slen = struct.unpack_from("<I", raw, off)[0]; off += 4
        off += slen
        off = _align(off, 4, 4)
        off += 8  # size + stride
    # layout.stride
    off = _align(off, 4, 4)
    off += 4  # stride (uint32)
    # data (sequence of float64)
    data_count = struct.unpack_from("<I", raw, off)[0]; off += 4
    off = _align(off, 4, 8)
    data = list(struct.unpack_from("<" + "d" * data_count, raw, off))
    return data


def decode_string(raw):
    """Decode std_msgs/String CDR message (length includes the NUL)."""
    slen = struct.unpack_from("<I", raw, 4)[0]
    return raw[8:8 + slen].split(b"\x00", 1)[0].decode(errors="replace")


def decode_compressed_image_header_ts(raw):
    """Extract header stamp from CompressedImage message."""
    sec = struct.unpack_from("<i", raw, 4)[0]
    nanosec = struct.unpack_from("<I", raw, 8)[0]
    return sec + nanosec / 1e9


def decode_compressed_image_data(raw):
    """Extract JPEG bytes from CompressedImage message."""
    off = 4  # CDR header
    off += 8  # header.stamp (sec + nanosec)
    # frame_id string
    slen = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += slen
    # align to 4
    cdr_off = off - 4
    if cdr_off % 4:
        off += 4 - cdr_off % 4
    # format string
    fmt_len = struct.unpack_from("<I", raw, off)[0]; off += 4
    off += fmt_len
    # align to 4
    cdr_off = off - 4
    if cdr_off % 4:
        off += 4 - cdr_off % 4
    # data (sequence of uint8)
    data_len = struct.unpack_from("<I", raw, off)[0]; off += 4
    data = raw[off:off + data_len]
    return bytes(data)


# ---------------------------------------------------------------------------
# mcap reader
# ---------------------------------------------------------------------------

def read_mcap(mcap_path):
    """Read mcap file and return dict: topic -> list of (publish_ts, decoded_msg).

    Also returns head camera header timestamps (master clock) and image data.
    """
    streams = {}
    cam_ts = []
    cam_images = []

    with open(mcap_path, "rb") as f:
        reader = make_reader(f)

        for schema, channel, message in reader.iter_messages():
            topic = channel.topic
            pub_ts = message.publish_time / 1e9

            if topic not in streams:
                streams[topic] = []

            if schema is None:
                continue

            schema_name = schema.name

            if "JointState" in schema_name:
                _, pos, vel, eff = decode_joint_state(message.data)
                streams[topic].append((pub_ts, {
                    "position": pos, "velocity": vel, "effort": eff
                }))

            elif "PoseStamped" in schema_name:
                hdr_ts, pos, quat = decode_pose_stamped(message.data)
                streams[topic].append((pub_ts, {
                    "position": pos, "quat": quat
                }))

            elif "Odometry" in schema_name:
                _, pos, quat, lin, ang = decode_odometry(message.data)
                streams[topic].append((pub_ts, {
                    "position": pos, "quat": quat, "linear": lin, "angular": ang
                }))

            elif "CompressedImage" in schema_name:
                hdr_ts = decode_compressed_image_header_ts(message.data)
                img_data = decode_compressed_image_data(message.data)
                streams[topic].append((pub_ts, img_data))

                if topic == "/camera_head_front/color/image_raw/compressed":
                    cam_ts.append(hdr_ts)
                    cam_images.append(img_data)

            elif "Float64MultiArray" in schema_name:
                data = decode_float64_multi_array(message.data)
                streams[topic].append((pub_ts, data))

            elif schema_name.endswith("/String"):
                streams[topic].append((pub_ts, decode_string(message.data)))

    return streams, cam_ts, cam_images


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def find_nearest(stream, target_ts):
    if not stream:
        return None
    lo, hi = 0, len(stream) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if stream[mid][0] < target_ts:
            lo = mid + 1
        else:
            hi = mid
    best = lo
    if lo > 0:
        if abs(stream[lo - 1][0] - target_ts) < abs(stream[lo][0] - target_ts):
            best = lo - 1
    return stream[best]


def find_last_at_or_before(stream, target_ts):
    """Last entry with ts <= target_ts, or None.

    Step-signal alignment, for values that hold until they change
    (action_source) rather than being sampled continuously.
    """
    if not stream:
        return None
    lo, hi = 0, len(stream)
    while lo < hi:
        mid = (lo + hi) // 2
        if stream[mid][0] <= target_ts:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return None
    return stream[lo - 1]


def quat_to_euler_xyz(quat):
    q = np.array(quat, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-6:
        return [0.0, 0.0, 0.0]
    return R.from_quat(q / norm).as_euler("xyz").tolist()


# ---------------------------------------------------------------------------
# Frame conversion
# ---------------------------------------------------------------------------

def build_frame(streams, frame_ts, odom_ref):
    """Build a JSON frame dict from mcap streams at timestamp frame_ts.

    Uses publish_time for nearest-neighbor alignment (not header stamp,
    because some topics like cmd pose_cmd may have header stamp = 0).
    """
    frame = {"timestamp": frame_ts}

    # --- Follow (slave) arm data ---
    for side in ["left", "right"]:
        pose_topic = f"/{side}_arm/end_pose"
        entry = find_nearest(streams.get(pose_topic, []), frame_ts)
        if entry:
            d = entry[1]
            frame[f"follow_{side}_position"] = d["position"].tolist()
            frame[f"follow_{side}_rotation"] = quat_to_euler_xyz(d["quat"])

        joint_topic = f"/{side}_arm/joint_states"
        grip_topic = f"/{side}_gripper/joint_states"
        arm_entry = find_nearest(streams.get(joint_topic, []), frame_ts)
        grip_entry = find_nearest(streams.get(grip_topic, []), frame_ts)

        arm_pos = arm_entry[1]["position"] if arm_entry else [0.0] * 6
        arm_vel = arm_entry[1]["velocity"] if arm_entry else [0.0] * 6
        arm_eff = arm_entry[1]["effort"] if arm_entry else [0.0] * 6

        g_pos = grip_entry[1]["position"] if grip_entry else [0.0]
        g_vel = grip_entry[1]["velocity"] if grip_entry else [0.0]
        g_eff = grip_entry[1]["effort"] if grip_entry else [0.0]

        frame[f"follow_{side}_joint_position"] = arm_pos + g_pos
        frame[f"follow_{side}_joint_velocity"] = arm_vel + g_vel
        frame[f"follow_{side}_joint_effort"] = arm_eff + g_eff
        frame[f"follow_{side}_gripper"] = g_pos[0] if g_pos else 0.0

    # --- Master (cmd) arm data ---
    for side in ["left", "right"]:
        pose_topic = f"/{side}_arm_cartesian_controller/pose_cmd"
        entry = find_nearest(streams.get(pose_topic, []), frame_ts)
        if entry:
            d = entry[1]
            frame[f"master_{side}_position"] = d["position"].tolist()
            frame[f"master_{side}_rotation"] = quat_to_euler_xyz(d["quat"])
        else:
            frame[f"master_{side}_position"] = [0.0, 0.0, 0.0]
            frame[f"master_{side}_rotation"] = [0.0, 0.0, 0.0]

        grip_topic = f"/{side}_gripper_controller/commands"
        g_entry = find_nearest(streams.get(grip_topic, []), frame_ts)
        if g_entry and g_entry[1]:
            frame[f"master_{side}_gripper"] = float(g_entry[1][0])
        else:
            frame[f"master_{side}_gripper"] = 0.0

        # Master joint data not available from cmd topics
        frame[f"master_{side}_joint_position"] = [0.0] * 7
        frame[f"master_{side}_joint_velocity"] = [0.0] * 7
        frame[f"master_{side}_joint_effort"] = [0.0] * 7

    # --- Head ---
    head_entry = find_nearest(streams.get("/head/joint_states", []), frame_ts)
    if head_entry:
        h = head_entry[1]
        frame["head_rotation"] = h["position"]
        if len(h["position"]) >= 2:
            frame["head_pitch"] = [h["position"][0], h["velocity"][0], h["effort"][0]]
            frame["head_yaw"] = [h["position"][1], h["velocity"][1], h["effort"][1]]
    else:
        frame["head_rotation"] = [0.0, 0.0]
        frame["head_pitch"] = [0.0, 0.0, 0.0]
        frame["head_yaw"] = [0.0, 0.0, 0.0]

    # --- Lift ---
    lift_entry = find_nearest(streams.get("/lift/joint_states", []), frame_ts)
    if lift_entry and lift_entry[1]["position"]:
        frame["lifting_mechanism_position"] = float(lift_entry[1]["position"][0])
    else:
        frame["lifting_mechanism_position"] = 0.0

    # --- Odom ---
    odom_entry = find_nearest(streams.get("/odom", []), frame_ts)
    if odom_entry:
        d = odom_entry[1]
        pos = d["position"]
        euler = quat_to_euler_xyz(d["quat"])
        frame["car_pose_odom_position"] = list(pos)
        frame["car_pose_odom_rotation"] = euler
        frame["velocity_decomposed_odom"] = [d["linear"][0], d["linear"][1], d["angular"][2]]

        if odom_ref is not None:
            ref_pos, ref_euler = odom_ref
            frame["car_pose_odom"] = [
                pos[0] - ref_pos[0],
                pos[1] - ref_pos[1],
                euler[2] - ref_euler[2],
            ]
        else:
            frame["car_pose_odom"] = [0.0, 0.0, 0.0]
    else:
        frame["car_pose_odom_position"] = [0.0, 0.0, 0.0]
        frame["car_pose_odom_rotation"] = [0.0, 0.0, 0.0]
        frame["velocity_decomposed_odom"] = [0.0, 0.0, 0.0]
        frame["car_pose_odom"] = [0.0, 0.0, 0.0]

    # --- Action provenance (step signal; "unknown" for older bags) ---
    src_entry = find_last_at_or_before(
        streams.get(ACTION_SOURCE_TOPIC, []), frame_ts
    )
    frame["action_source"] = src_entry[1] if src_entry else "unknown"

    return frame


# ---------------------------------------------------------------------------
# Video writing
# ---------------------------------------------------------------------------

class FFmpegVideoWriter:
    def __init__(self, output_path, fps, width, height, crf=23, gop=20):
        self._proc = None
        self._frame_count = 0
        self._output_path = output_path

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "image2pipe", "-vcodec", "mjpeg",
            "-framerate", str(fps), "-i", "-",
            "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", str(crf), "-g", str(gop), "-keyint_min", str(gop),
            "-sc_threshold", "0",
            "-r", str(fps), "-s", f"{width}x{height}",
            output_path,
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

    def write_jpeg(self, data):
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("ffmpeg process exited")
        self._proc.stdin.write(data)
        self._frame_count += 1

    def close(self):
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
            self._proc.stdin = None
        stderr = b""
        try:
            stderr = self._proc.communicate(timeout=10)[1]
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.communicate()
        if self._proc.returncode not in (0, None):
            logger.error("ffmpeg exited with code %d: %s",
                         self._proc.returncode,
                         stderr.decode("utf-8", errors="replace"))
        self._proc = None

    @property
    def frame_count(self):
        return self._frame_count


def get_image_size(jpeg_bytes):
    import cv2
    np_arr = np.frombuffer(jpeg_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode JPEG for size detection")
    return img.shape[:2]  # (h, w)


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(mcap_path, output_base_dir, fps, crf=23, gop=20):
    """Convert a single mcap file to training data format.

    Output directory = output_base_dir/<mcap_basename_without_ext>/
    JSON file = <mcap_basename_without_ext>.json inside the output directory.

    Returns True on success.
    """
    mcap_basename = os.path.basename(mcap_path)
    # Remove extension(s): "async_test_0.mcap" -> "async_test_0"
    stem = mcap_basename
    for ext in (".mcap.zstd", ".mcap"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break

    episode_name = stem
    output_dir = os.path.join(output_base_dir, stem)

    logger.info("Reading mcap: %s", mcap_path)
    streams, cam_ts, cam_images = read_mcap(mcap_path)

    logger.info("  Topics: %d", len(streams))
    for t in sorted(streams.keys()):
        logger.info("    %s: %d messages", t, len(streams[t]))

    logger.info("  Head camera frames: %d", len(cam_ts))
    if not cam_ts:
        logger.error("No head camera frames found!")
        return False

    os.makedirs(output_dir, exist_ok=True)

    # Compute odom reference from first frame
    odom_ref = None
    odom_entry = find_nearest(streams.get("/odom", []), cam_ts[0])
    if odom_entry:
        d = odom_entry[1]
        odom_ref = (d["position"], quat_to_euler_xyz(d["quat"]))

    # Initialize video writers on first frame
    image_topics = {
        "face_view": ("/camera_head_front/color/image_raw/compressed", "faceImg.mp4"),
        "left_wrist_view": ("/camera1/usb_cam1/image_raw/image_compressed", "leftImg.mp4"),
        "right_wrist_view": ("/camera3/usb_cam3/image_raw/image_compressed", "rightImg.mp4"),
    }

    video_writers = {}
    json_data = []

    for i, frame_ts in enumerate(cam_ts):
        # Build JSON frame
        frame = build_frame(streams, frame_ts, odom_ref)
        json_data.append(frame)

        # Write video frames
        for name, (topic, filename) in image_topics.items():
            entry = find_nearest(streams.get(topic, []), frame_ts)
            if entry is None:
                continue
            img_bytes = entry[1]
            if img_bytes is None:
                continue

            if name not in video_writers:
                h, w = get_image_size(img_bytes)
                path = os.path.join(output_dir, filename)
                video_writers[name] = FFmpegVideoWriter(
                    path, fps=fps, width=w, height=h, crf=crf, gop=gop
                )
                logger.info("Video writer: %s (%dx%d @ %.1ffps)", name, w, h, fps)

            video_writers[name].write_jpeg(img_bytes)

        if (i + 1) % 100 == 0:
            logger.info("  Processed %d/%d frames", i + 1, len(cam_ts))

    # Close video writers
    for name, writer in video_writers.items():
        writer.close()
        logger.info("  %s: %d frames", name, writer.frame_count)

    # Write JSON
    duration = 0.0
    if len(json_data) >= 2:
        duration = json_data[-1]["timestamp"] - json_data[0]["timestamp"]

    json_doc = {
        "name": episode_name,
        "parse_version": "robot-bridge-v260630",
        "total": len(json_data),
        "fps": fps,
        "data": json_data,
    }
    json_path = os.path.join(output_dir, f"{episode_name}.json")
    with open(json_path, "w") as f:
        json.dump(json_doc, f)

    logger.info("Conversion complete: %d frames, %.2fs", len(json_data), duration)
    logger.info("  Output: %s", output_dir)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert mcap bag(s) to training data format (JSON + MP4)"
    )
    parser.add_argument(
        "--input", required=True,
        help="Directory containing .mcap files, or a single .mcap file",
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Base output directory (each mcap gets a subdirectory)",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Video FPS (default 30)")
    parser.add_argument("--crf", type=int, default=23, help="H.264 CRF (default 23)")
    parser.add_argument("--gop", type=int, default=20, help="H.264 GOP/keyframe interval (default 20)")
    args = parser.parse_args()

    # Collect mcap files
    import glob
    mcap_files = []
    if os.path.isdir(args.input):
        mcap_files = sorted(glob.glob(os.path.join(args.input, "*.mcap")))
    elif os.path.isfile(args.input):
        mcap_files = [args.input]
    else:
        logger.error("Path not found: %s", args.input)
        sys.exit(1)

    if not mcap_files:
        logger.error("No mcap files found in: %s", args.input)
        sys.exit(1)

    logger.info("Found %d mcap file(s) to convert", len(mcap_files))
    success_count = 0
    for mcap_path in mcap_files:
        logger.info("=" * 60)
        logger.info("Converting: %s", mcap_path)
        try:
            if convert(mcap_path, args.output_dir, args.fps, args.crf, args.gop):
                success_count += 1
        except Exception:
            logger.exception("Failed to convert: %s", mcap_path)

    logger.info("=" * 60)
    logger.info("Done: %d/%d converted successfully", success_count, len(mcap_files))
    sys.exit(0 if success_count == len(mcap_files) else 1)


if __name__ == "__main__":
    main()
