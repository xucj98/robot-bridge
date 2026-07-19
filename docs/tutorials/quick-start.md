1. install robot bridge on policy server (openpi)
    ssh -A policy-server
    mkdir -p ~/Projects

    # install openpi [remote]
    cd ~/Projects
    git clone openpi
    cd openpi
    install openpi 
        install uv
        uv sync ...
    uv pip install pip
    
    # install robot-bridge [remote]
    cd ~/Projects
    git clone robot-bridge
    cd robot-bridge
    source ~/Projects/openpi/.venv/bin/activate
    pip install -e .

2. set env var on policy server

    ssh policy-server

    # set env vars [remote]
    echo "source ~/.robot_bridge_env.sh" >> ~/.bashrc
    echo "source ~/.robot_bridge_env.sh" >> ~/.profile
    
    echo "export RB_REPO=\$HOME/Projects/robot-bridge" >> ~/.robot_bridge_env.sh
    echo "export RB_OPENPI_POLICY_DIR=<policy-dir>" >> ~/.robot_bridge_env.sh
    # 老 checkpoint（无 metadata/ 目录）才需要:
    # echo "export RB_OPENPI_POLICY_CONFIG=<config-name>" >> ~/.robot_bridge_env.sh
    echo "export RB_POLICY_PORT=8946" >> ~/.robot_bridge_env.sh
    
3. run policy server 
    # [local]
    bash scripts/remote_server/run_policy_server.sh
    
    ---
    # First run will download .cache/openpi/big_vision/paligemma_tokenizer.model 
    # Until WebSocket server listening on 0.0.0.0:8946

4. offline dataset test
    ssh robot-server

    # set env & run [remote]
    echo "export RB_X2ROBOT_OFFLINE_DATASET_DIR=<dataset-dir>" >> ~/.robot_bridge_env.sh

    cd ~/Projects/robot-bridge
    bash scripts/tests/openpi/test_pi0_offline_e2e.sh
    
    ---
    # Test result will be written in logs/


5. install robot bridge on robot
    # [local]
    bash scripts/deployment/x1pro.sh robot-server
    # If the robot cannot access GitHub directly:
    bash scripts/deployment/x1pro.sh --proxy 172.27.240.1:7897 robot-server

    # or manually:
    # If ssh-agent is already configured, this is enough:
    ssh -A robot-server

    # Otherwise, start a task-local agent first, then ssh -A:
    eval "$(ssh-agent -s)"
    ssh-add ~/.ssh/id_ed25519
    ssh -A robot-server

    # install [remote]
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3.12-venv curl

    cd ~/Projects
    git clone --depth 1 git@github.com:xucj98/robot-bridge.git
    git clone --depth 1 git@github.com:X-Square-Robot/sdk_robot.git

    cd ~/Projects/sdk_robot
    python3 -m venv .venv --prompt sdk_robot
    .venv/bin/python -m pip install --upgrade pip
    curl -L -o /tmp/x2robot-1.0.9-py3-none-any.whl https://github.com/X-Square-Robot/sdk_robot/releases/download/v1.0.9/x2robot-1.0.9-py3-none-any.whl
    .venv/bin/python -m pip install /tmp/x2robot-1.0.9-py3-none-any.whl

    cd ~/Projects/robot-bridge
    ~/Projects/sdk_robot/.venv/bin/python -m pip install -e .

    # set env var [remote]
    touch ~/.robot_bridge_env.sh
    grep -qxF 'source ~/.robot_bridge_env.sh' ~/.bashrc || echo 'source ~/.robot_bridge_env.sh' >> ~/.bashrc
    grep -qxF 'source ~/.robot_bridge_env.sh' ~/.profile || echo 'source ~/.robot_bridge_env.sh' >> ~/.profile

    echo "export RB_REPO=\$HOME/Projects/robot-bridge" >> ~/.robot_bridge_env.sh
    echo "export RB_ROBOT_PORT=9946" >> ~/.robot_bridge_env.sh
    echo "export RB_ROBOT_PY=\$HOME/Projects/sdk_robot/.venv/bin/python" >> ~/.robot_bridge_env.sh
    echo "export RB_X1PRO_SDK_URL=x2://127.0.0.1:50051" >> ~/.robot_bridge_env.sh

    # [local, after exiting remote ssh]
    ssh-agent -k
