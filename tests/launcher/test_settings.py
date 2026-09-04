"""设置文件的读写 —— 重点是"其余行一个字节不动"和"拿不准就不写"。"""

import pytest

from robot_bridge.launcher import settings as st

# 一份贴近现场的文件：注释掉的旧机器、行尾注释、非 RB 行、末尾无换行
SAMPLE = """\
# 本机环境
export RB_POLICY_SSH=jx-4090-2
export RB_POLICY_URL=ws://172.16.12.22:8946

# export RB_ROBOT_SSH=jx-x1pro-H1
# export RB_ROBOT_URL=ws://172.16.12.41:9946

export RB_ROBOT_SSH=xr@172.16.12.118   # 369 那套
export RB_ROBOT_URL=ws://172.16.12.118:9946
export RB_MASTER_URL=ws://127.0.0.1:9948

export RB_REPO=$HOME/Projects/robot-bridge
export RB_ROBOT_PORT=9948
export RB_PY=/home/xr/Projects/sdk_robot/.venv/bin/python
alias rb='cd $RB_REPO'"""


def write_env(home, text=SAMPLE):
    path = st.env_file(home)
    path.write_text(text, encoding="utf-8")
    return path


# ----------------------------------------------------------------------
# 解析
# ----------------------------------------------------------------------
def test_reads_managed_keys_and_ignores_comments(tmp_path):
    write_env(tmp_path)
    s = st.read(tmp_path)

    assert s.value("RB_ROBOT_SSH") == "xr@172.16.12.118"   # 行尾注释被剥掉
    assert s.value("RB_POLICY_URL") == "ws://172.16.12.22:8946"
    assert s.value("RB_ROBOT_URL") == "ws://172.16.12.118:9946"
    assert s.value("RB_MASTER_URL") == "ws://127.0.0.1:9948"
    assert all(e.editable for e in s.entries.values())
    # 注释掉的旧机器不算出现过
    assert s.entries["RB_ROBOT_SSH"].lines == [8]


def test_other_rb_keys_are_readonly_context(tmp_path):
    write_env(tmp_path, SAMPLE + "\nexport RB_HOSTNAME=$(hostname)\n")
    s = st.read(tmp_path)
    assert s.others["RB_ROBOT_PORT"] == "9948"
    assert s.others["RB_PY"].endswith("sdk_robot/.venv/bin/python")
    # $HOME 是部署脚本写的常见形式，只读展示要认它
    assert s.others["RB_REPO"] == f"{tmp_path}/Projects/robot-bridge"
    # 命令替换的结果只有 shell 知道，不展示也不接管
    assert "RB_HOSTNAME" not in s.others


def test_expand_home(tmp_path):
    assert st.expand_home("$HOME/x", tmp_path) == f"{tmp_path}/x"
    assert st.expand_home("${HOME}/x", tmp_path) == f"{tmp_path}/x"
    assert st.expand_home("$(hostname)", tmp_path) is None
    assert st.expand_home("`hostname`", tmp_path) is None


def test_missing_key_is_absent_but_editable(tmp_path):
    write_env(tmp_path, "export RB_PY=/usr/bin/python3\n")
    s = st.read(tmp_path)
    entry = s.entries["RB_ROBOT_SSH"]
    assert entry.value is None and entry.editable and entry.lines == []


@pytest.mark.parametrize("line", [
    "export RB_ROBOT_SSH=$(cat /tmp/host)",          # 命令替换
    'export RB_ROBOT_SSH="$RB_FALLBACK"',            # 变量展开
    "RB_ROBOT_SSH=xr@172.16.12.118",                 # 不带 export
    "[ -n \"$X\" ] && export RB_ROBOT_SSH=xr@1.2.3.4",  # 内联在别的命令里
])
def test_non_plain_forms_are_not_managed(tmp_path, line):
    write_env(tmp_path, line + "\n")
    entry = st.read(tmp_path).entries["RB_ROBOT_SSH"]
    assert not entry.editable
    assert "不接管" in entry.reason


def test_duplicate_key_is_not_managed(tmp_path):
    write_env(tmp_path, "export RB_ROBOT_SSH=xr@1.1.1.1\n"
                        "export RB_ROBOT_SSH=xr@2.2.2.2\n")
    entry = st.read(tmp_path).entries["RB_ROBOT_SSH"]
    assert not entry.editable
    assert "重复出现" in entry.reason
    # 展示的是 shell 实际生效的那个（最后一次）
    assert entry.value == "xr@2.2.2.2"


def test_quoted_values(tmp_path):
    write_env(tmp_path, 'export RB_ROBOT_SSH="xr@172.16.12.118"\n'
                        "export RB_POLICY_URL='ws://1.2.3.4:8946'  # 备用\n")
    s = st.read(tmp_path)
    assert s.value("RB_ROBOT_SSH") == "xr@172.16.12.118"
    assert s.value("RB_POLICY_URL") == "ws://1.2.3.4:8946"


def test_missing_file_raises_and_creates_nothing(tmp_path):
    with pytest.raises(st.SettingsError, match="x1pro_master.sh"):
        st.read(tmp_path)
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------
# 校验与派生
# ----------------------------------------------------------------------
def test_validate_robot_ssh():
    assert st.validate_robot_ssh(" xr@172.16.12.118 ") == "xr@172.16.12.118"
    # 现场每台机器的 RB_ROBOT_SSH 都是 ~/.ssh/config 里的别名，也要收
    assert st.validate_robot_ssh("jx-x1pro-369") == "jx-x1pro-369"
    for bad in ("xr@1.2.3.4 ; rm -rf /", "xr@1.2.3.4:9946", ""):
        with pytest.raises(st.SettingsError, match="格式不对"):
            st.validate_robot_ssh(bad)


def test_robot_url_resolves_aliases_through_ssh():
    """别名不是 DNS 名，host 由 ssh -G 给出。"""
    assert st.robot_url_from_ssh("jx-x1pro-369",
                                 resolver=lambda t: "172.16.12.118") \
        == "ws://172.16.12.118:9946"
    with pytest.raises(st.SettingsError, match="解析不出"):
        st.robot_url_from_ssh("jx-x1pro-369", resolver=lambda t: "")


def test_validate_policy_url():
    assert st.validate_policy_url("ws://172.16.12.22:8946/") == "ws://172.16.12.22:8946"
    for bad in ("172.16.12.22:8946", "http://172.16.12.22:8946", "ws://172.16.12.22"):
        with pytest.raises(st.SettingsError):
            st.validate_policy_url(bad)


def test_derive():
    values = st.derive("xr@172.16.12.118", "ws://172.16.12.22:8947")
    assert values == {
        "RB_ROBOT_SSH": "xr@172.16.12.118",
        "RB_POLICY_URL": "ws://172.16.12.22:8947",
        "RB_ROBOT_URL": "ws://172.16.12.118:9946",
        "RB_MASTER_URL": "ws://127.0.0.1:9948",
    }


def test_robot_pose_defaults_off_for_old_env_file(tmp_path):
    write_env(tmp_path)
    enabled, pose = st.robot_pose(st.read(tmp_path))
    assert enabled is False
    assert pose.as_dict() == {"lift": 0.4, "head_yaw": 0.0, "head_pitch": 0.3}


def test_derive_and_read_robot_pose(tmp_path):
    path = write_env(tmp_path)
    updates = st.derive_robot_pose(True, "0.52", "-0.4", "0.25")
    assert updates == {
        "RB_ROBOT_INIT_POSE_ENABLED": "1",
        "RB_ROBOT_LIFT_POSITION": "0.52",
        "RB_ROBOT_HEAD_YAW": "-0.4",
        "RB_ROBOT_HEAD_PITCH": "0.25",
    }
    st.write(updates, tmp_path)
    enabled, pose = st.robot_pose(st.read(tmp_path))
    assert enabled is True
    assert pose.as_dict() == {"lift": 0.52, "head_yaw": -0.4, "head_pitch": 0.25}
    assert "export RB_ROBOT_INIT_POSE_ENABLED=1" in path.read_text()


@pytest.mark.parametrize("values", [
    (True, -0.01, 0, 0.3),
    (True, 0.4, 1.21, 0.3),
    (True, 0.4, 0, 0.91),
    (True, "nan", 0, 0.3),
])
def test_robot_pose_rejects_invalid_values(values):
    with pytest.raises(st.SettingsError):
        st.derive_robot_pose(*values)


# ----------------------------------------------------------------------
# 写入
# ----------------------------------------------------------------------
def test_write_touches_only_managed_lines(tmp_path):
    path = write_env(tmp_path)
    before = path.read_text(encoding="utf-8").splitlines()

    st.write(st.derive("xr@172.16.12.99", "ws://172.16.12.22:8947"), tmp_path)

    after = path.read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before)
    changed = {i for i, (a, b) in enumerate(zip(before, after)) if a != b}
    # 只有 RB_POLICY_URL(第 3 行)、RB_ROBOT_SSH(8)、RB_ROBOT_URL(9) 变了
    # （RB_MASTER_URL 的值没变），行号 1-based → 索引 -1
    assert changed == {2, 7, 8}
    assert after[7] == "export RB_ROBOT_SSH=xr@172.16.12.99"
    assert after[8] == "export RB_ROBOT_URL=ws://172.16.12.99:9946"
    # 注释、空行、alias、含 $ 的行原样保留
    assert "# export RB_ROBOT_SSH=jx-x1pro-H1" in after
    assert "alias rb='cd $RB_REPO'" in after
    assert "export RB_REPO=$HOME/Projects/robot-bridge" in after


def test_write_appends_missing_keys_under_marker(tmp_path):
    path = write_env(tmp_path, "export RB_PY=/usr/bin/python3\n")
    st.write(st.derive("xr@172.16.12.99", "ws://1.2.3.4:8946"), tmp_path)
    text = path.read_text(encoding="utf-8")
    assert st.MARKER in text
    assert "export RB_ROBOT_SSH=xr@172.16.12.99" in text
    assert text.startswith("export RB_PY=/usr/bin/python3\n")


def test_write_locates_by_key_not_position(tmp_path):
    """x1pro_master.sh 重跑会把它的键移到文件末尾 —— 定位不能依赖行位置。"""
    path = write_env(tmp_path,
                     "export RB_ROBOT_SSH=xr@1.1.1.1\n"
                     "# 中间插一堆别的\n"
                     "export RB_POLICY_URL=ws://1.1.1.1:8946\n"
                     f"{st.MARKER}\n"
                     "export RB_ROBOT_URL=ws://1.1.1.1:9946\n"
                     "export RB_MASTER_URL=ws://127.0.0.1:9948\n"
                     "export RB_PY=/usr/bin/python3\n")
    st.write(st.derive("xr@2.2.2.2", "ws://3.3.3.3:8946"), tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "export RB_ROBOT_SSH=xr@2.2.2.2"
    assert lines[2] == "export RB_POLICY_URL=ws://3.3.3.3:8946"
    assert lines[4] == "export RB_ROBOT_URL=ws://2.2.2.2:9946"
    assert lines[-1] == "export RB_PY=/usr/bin/python3"   # 没被挪动


def test_write_keeps_backup(tmp_path):
    path = write_env(tmp_path)
    original = path.read_text(encoding="utf-8")
    st.write({"RB_POLICY_URL": "ws://9.9.9.9:8946"}, tmp_path)
    assert path.with_suffix(".sh.bak").read_text(encoding="utf-8") == original
    assert not path.with_suffix(".sh.tmp").exists()


def test_write_refuses_non_editable_key(tmp_path):
    write_env(tmp_path, "export RB_ROBOT_SSH=$(cat /tmp/h)\n")
    with pytest.raises(st.SettingsError, match="不接管"):
        st.write({"RB_ROBOT_SSH": "xr@1.2.3.4"}, tmp_path)


def test_write_refuses_unmanaged_key_and_unsafe_value(tmp_path):
    write_env(tmp_path)
    with pytest.raises(st.SettingsError, match="不管理"):
        st.write({"RB_PY": "/usr/bin/python3"}, tmp_path)
    with pytest.raises(st.SettingsError, match="特殊字符"):
        st.write({"RB_ROBOT_SSH": "xr@1.2.3.4; rm -rf /"}, tmp_path)


def test_write_is_atomic_on_refusal(tmp_path):
    """校验失败时文件一个字节都不该变（先全校验再落盘）。"""
    path = write_env(tmp_path)
    original = path.read_text(encoding="utf-8")
    with pytest.raises(st.SettingsError):
        st.write({"RB_ROBOT_SSH": "xr@1.2.3.4", "RB_PY": "/x"}, tmp_path)
    assert path.read_text(encoding="utf-8") == original
