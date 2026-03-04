from real_env import create_real_env
from rl_games.common import env_configurations
import utils
import numpy as np
import rclpy
import cv2
import torch
import time
import threading
import sys
import argparse

# Add rl_games to path to import encoder config
sys.path.append('/home/maggiewang/Workspace/rl_games_isaacsim')
from rl_games.algos_torch.encoders_cfg import HistoryEncoderCfg, ACTIVE_CONFIG, USE_HAMMER

# Model path mappings based on encoders_cfg configurations
T_BLOCK_MODEL_PATHS = {
    "domain_randomization": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower5/2025-08-31_00-20-30/nn/last_xarm_push_ik_rel_newisaaclab_com_slower5_ep_1200_rew_19227.09.pth",
    "rma_phase2": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower5/2025-08-31_18-45-47/nn/last_xarm_push_ik_rel_newisaaclab_com_slower5_ep_850_rew_5593.9854.pth",
    "rma_phase1": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower5_phase15/2025-09-29_23-14-03/nn/last_xarm_push_ik_rel_newisaaclab_com_slower5_phase15_ep_1000_rew_8355.065.pth",
    "rma_phase2_ensemble": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower5_phase15/2025-09-30_16-34-35/nn/last_xarm_push_ik_rel_newisaaclab_com_slower5_phase15_ep_1400_rew_5658.8823.pth",
}

HAMMER_MODEL_PATHS = {
    "domain_randomization": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_hammer_difffinalyaw/2025-09-11_13-34-18/nn/last_xarm_push_ik_rel_newisaaclab_com_hammer_difffinalyaw_ep_2400_rew_1384.5382.pth",
    "rma_phase1": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_hammer_difffinalyaw/2025-09-11_13-34-28/nn/last_xarm_push_ik_rel_newisaaclab_com_hammer_difffinalyaw_ep_2400_rew_1637.7915.pth",
    "rma_phase2_ensemble": "/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_hammer_difffinalyaw/2025-09-12_00-33-34/nn/last_xarm_push_ik_rel_newisaaclab_com_hammer_difffinalyaw_ep_5000_rew_1515.5112.pth",
}

def get_model_path_for_config(config_name: str, use_hammer: bool) -> str:
    """Get the model path for a given configuration"""
    MODEL_PATHS = None
    if use_hammer:
        MODEL_PATHS = HAMMER_MODEL_PATHS
    else:
        MODEL_PATHS = T_BLOCK_MODEL_PATHS

    if config_name not in MODEL_PATHS:
        raise ValueError(f"No model path found for configuration '{config_name}'. Available configs: {list(MODEL_PATHS.keys())}")
    return MODEL_PATHS[config_name]

def get_com_sigma_for_config(config_name: str, use_hammer: bool) -> tuple[float, float]:
    """Get COM value and sigma for a given configuration"""
    if use_hammer:
        if config_name == "rma_phase1":
            return (1.1, 0.0)
        elif config_name in ["rma_phase2_vlm", "rma_phase2_ensemble"]:
            return (0.89, 0.12)
        else:
            return (0.0, 0.0)
    else:
        if config_name == "rma_phase1":
            return (0.0, 0)
        elif config_name in ["rma_phase2_vlm", "rma_phase2_ensemble"]:
            return (0.6, 0.1)
        else:
            return (0.0, 0.0)

def truncate_float(val, decimals=4):
    return f"{val:.{decimals}f}"

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run real robot policy execution')
    parser.add_argument('--tblock_deg', type=float, default=0.0, 
                       help='Block yaw angle in degrees (default: 0.0)')
    args = parser.parse_args()

    # Init ROS and create the node
    rclpy.init()
    node = rclpy.create_node("real_world_policy_execution")

    # Start spinning before environment needs it
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    # Automatically select model path and COM/sigma values based on encoders_cfg
    print(f"Active configuration: {ACTIVE_CONFIG}")
    print(f"Using hammer: {USE_HAMMER}")
    policy_path = get_model_path_for_config(ACTIVE_CONFIG, USE_HAMMER)
    com_value, sigma_value = get_com_sigma_for_config(ACTIVE_CONFIG, USE_HAMMER)
    print(f"Selected model path: {policy_path}")
    print(f"COM value: {com_value}, Sigma value: {sigma_value}")

    # Register the environment with RL-Games
    env_configurations.register(
        "RealWorldEnv-v0",
        {
            "vecenv_type": "BaseVecEnv",
            "env_creator": lambda **kwargs: create_real_env(
                cnn_model=None,
                node=node,
                policy_path=policy_path,
                tblock_deg=args.tblock_deg,
                com_value=com_value,
                sigma_value=sigma_value
            ),
        },
    )

    # Load the trained policy
    agent = utils.load_agent(policy_path)

    env = agent.env  # Retrieve the environment created by RL-Games
    print("Retrieved environment from RL-Games.")
    print("Policy path: ", policy_path)

    # Reset and run the environment loop
    obs = env.reset()

    torch.set_printoptions(precision=4, sci_mode=False)
    try:
        while True:
            with torch.inference_mode():
                obs_tensor = agent.obs_to_torch(obs)
                action, z, ensemble_stats = agent.get_action(obs_tensor, is_deterministic=True)

                # Convert action to numpy array
                action = action.cpu().numpy() if isinstance(action, torch.Tensor) else action
                z = z.cpu().numpy() if isinstance(z, torch.Tensor) else z
                
                # Handle ensemble statistics
                if ensemble_stats is not None:
                    theta_ens, sigma_ens = ensemble_stats
                    theta_ens_np = theta_ens.detach().cpu().numpy() if isinstance(theta_ens, torch.Tensor) else theta_ens
                    sigma_ens_np = sigma_ens.detach().cpu().numpy() if isinstance(sigma_ens, torch.Tensor) else sigma_ens
                    
                    # Set ensemble stats in environment for logging
                    env.set_ensemble_stats(theta_ens_np, sigma_ens_np)
                
                obs, _, done, _ = env.step(action, z)
                if done:
                    print("Episode finished. Shutting down...")
                    cv2.destroyAllWindows()
                    env.arm.set_state(4)  # Set to STOPPED
                    env.arm.disconnect()
                    break
    finally:
        print("Shutting down robot...")
        env.arm.set_state(4)  # Set to STOPPED
        env.arm.disconnect()  # Optional cleanup
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
