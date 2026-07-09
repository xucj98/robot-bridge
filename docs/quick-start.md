1. install robot bridge on policy server (openpi)
    ssh policy-server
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
    
    echo "export RB_OPENPI_POLICY_CONFIG=<config-name>" >> ~/.robot_bridge_env.sh
    echo "export RB_OPENPI_POLICY_DIR=<policy-dir>" >> ~/.robot_bridge_env.sh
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


5. install robot bridge on robot
