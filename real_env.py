import math
import os
import time

import cv2
import numpy as np
import torch
from gymnasium import Env, spaces
from scipy.spatial.transform import Rotation as R
import cv2.aruco as aruco

from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, QoSReliabilityPolicy

from data_logger import DataLogger, EpisodeMetrics, ThrottledLogger

# Import encoder configuration to get proper dimensions
import sys
sys.path.append('/home/maggiewang/Workspace/rl_games_isaacsim')
from rl_games.algos_torch.encoders_cfg import HistoryEncoderCfg, ACTIVE_CONFIG, USE_HAMMER

# XArm imports
from xarm.wrapper import XArmAPI

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def create_real_env(cnn_model, node, policy_path, tblock_deg=0.0, com_value=0.0, sigma_value=0.0):
    """
    Factory method to create the RealWorldEnv with explicit parameters.
    """
    return RealWorldEnv(cnn_model, node, policy_path, tblock_deg, com_value, sigma_value)


class RealWorldEnv(Env):
    def __init__(self, cnn_model, node, policy_path, tblock_deg=0.0, com_value=0.0, sigma_value=0.0):
        """
        Initialize the real-world environment for RL.
        Args:
            cnn_model (torch.nn.Module): Pretrained CNN model for object pose estimation.
            node (rclpy.node.Node): ROS 2 node for communication.
        """

        self.cnn_model = cnn_model
        print("Initializing RealWorldEnv...")
        
        self.node = node  # ROS 2 node
        
        # Load encoder configuration for proper dimensions
        self.encoder_cfg = HistoryEncoderCfg()
        
        # Deployment configuration flags - automatically determined from ACTIVE_CONFIG
        self.use_ensemble = self.encoder_cfg.use_ensemble
        self.use_vlm_blending = self.encoder_cfg.use_vlm_blending
        self.is_rma = (self.encoder_cfg.phase == 2)  # Only phase 2 is true RMA (history encoder)
        
        print(f"[Config] Auto-detected deployment flags: use_ensemble={self.use_ensemble}, use_vlm_blending={self.use_vlm_blending}, is_rma={self.is_rma}")
        
        # Validate deployment configuration
        if self.use_vlm_blending and not self.use_ensemble:
            raise ValueError("VLM blending requires ensemble mode to be enabled")
        if self.node is None:
            raise ValueError("A valid ROS 2 node must be provided to RealWorldEnv.")

        self.policy_path = policy_path
        self.tblock_deg = tblock_deg  # Store block yaw angle
        self.com_value = com_value    # Store COM value from config
        self.sigma_value = sigma_value  # Store sigma value from config
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Define target object pose
        pos = [0.3, -0.2, 0.04]  # Translation (x, y, z)
        roll, pitch, yaw = 0.0, 0.0, 0.0  # RPY angles
        rotation = R.from_euler("xyz", [roll, pitch, yaw])  # Specify XYZ order
        quaternion = rotation.as_quat()  # [qx, qy, qz, qw] format

        # Reorder to [qw, qx, qy, qz]
        quaternion = [
            float(quaternion[3]),
            float(quaternion[0]),
            float(quaternion[1]),
            float(quaternion[2]),
        ]

        if USE_HAMMER:
            quaternion = [0.9239, 0.0000, 0.0000, 0.3827,]

        # Combine translation and quaternion
        pose_7dof = pos + quaternion  # [x, y, z, qw, qx, qy, qz]
        self.target_object_poses = np.array(pose_7dof, dtype=np.float32)
        print("Target object pose:", pose_7dof)

        # Actions from the previous step
        self.prev_actions = np.zeros(
            2, dtype=np.float32
        )  # Matches action space dimensions

        # Configure gym observation and action spaces
        self._configure_gym_env_spaces()

        # End effector position and quaternion
        self.ee_pos = [0.0, 0.0, 0.0]
        self.ee_quat = [1.0, 0.0, 0.0, 0.0]

        # Limit command frequency
        self.last_command_time = time.time()
        self.command_interval = 1.0  # Interval in seconds

        self.arm = XArmAPI('192.168.1.219')
        self.arm.motion_enable(enable=True)
        self.arm.set_mode(0)
        self.arm.set_state(0)

        self.object_pose = None

        # Use best effort QoS to match the publisher's QoS settings
        qos_profile = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, depth=10)
        mocap_name = '/vrpn_mocap/hammer_maggie/pose' if USE_HAMMER else '/vrpn_mocap/tblock_final/pose'
        self.mocap_subscription = self.node.create_subscription(
            PoseStamped,
            mocap_name,
            self.mocap_callback,
            qos_profile)
        self.mocap_subscription  # prevent unused variable warning

        ### Metrics
        self.episode_start_time = time.time()
        self.last_movement_time = time.time()
        self.position_history = []
        self.stationary_threshold = 0.005  # 0.5cm movement threshold
        self.stationary_duration = 25.0  # 15 seconds of stillness

        # Initialize data logger
        self.logger = DataLogger()
        
        # Success tracking
        self.success_start_time = None  # When success criteria was first met
        self.success_confirmation_duration = 2.0  # Need to stay successful for 2 seconds

        self._history_len = 10
        self.policy_obs_dim = 18
        # Add 1 to store the current observation
        self.obs_history = np.zeros((self._history_len + 1, self.policy_obs_dim), dtype=np.float32)
        self.theta_vlm = np.array([1.0], dtype=np.float32)
        self.sigma_vlm = np.array([0.1], dtype=np.float32)  # Initialize sigma_vlm early
        
        # Calculate physics props based on deployment mode
        if self.use_ensemble and self.use_vlm_blending:
            self.num_physics_props = 3  # theta_sim + theta_vlm + sigma_vlm
        elif self.use_ensemble:
            self.num_physics_props = 1  # theta_sim only
        else:
            self.num_physics_props = 1  # theta_vlm only (standard RMA)


    def _configure_gym_env_spaces(self):
        """Configure observation and action spaces for Gym."""
        # Calculate total observation dimension
        total_observation_dim = (
              7  # embeddings
            + 7  # target_object_poses (pos + quaternion)
            + 2  # actions (dx dy dz droll dpitch dyaw and fingers) (NOTE xy for now)
            + 2  # ee_position (NOTE xy for now)
            + 1  # com offset (should be self.num_physics_props)
        )

        # Define flattened observation space
        self.observation_space = spaces.Box(
            low=-5, high=5, shape=(total_observation_dim,), dtype=np.float32
        )

        # Action space
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
    

    def reset(self):
        """
        Reset the environment and return the initial observation.
        """
        print("--- In reset ---")

        # Wait for valid mocap observation
        while self.object_pose is None:
            self.object_pose = self.get_observation_mocap()

        # Print the initial observation once
        self.get_observation(print_obs=True)

        # Allow mocap to stabilize
        for _ in range(40):
            self.object_pose = self.get_observation_mocap()

        # Move EE to default pose
        default_ee_pos = [0.3, 0.0, 0.02 + 0.195]
        # wxyz format (point down)
        default_ee_quat = [0.0, 0.0, 1.0, 0.0]
        self.send_ee_pose(default_ee_pos, default_ee_quat, speed=100)

        print("Sent robot to default end-effector pose.")

        # Wait for the robot to reach the default pose
        time.sleep(4)

        # Reset previous actions
        self.prev_actions = np.zeros(
            2, dtype=np.float32
        )

        # Reset metrics
        self.episode_start_time = time.time()
        self.last_movement_time = time.time()
        self.position_history = []

        # Get model config from the ACTIVE_CONFIG
        self.logger.start_episode(target_pose=self.target_object_poses, 
                                 model_config=ACTIVE_CONFIG, 
                                 tblock_deg=self.tblock_deg)

        return self.get_observation(print_obs=True)

    def step(self, action, z):
        """
        Take a step in the environment by sending commands to the robot.
        Args:
            action (numpy.ndarray): Action predicted by the policy (normalized).
        Returns:
            obs (dict): Updated observation.
            reward (float): Reward for the current step.
            done (bool): Whether the episode is complete.
            info (dict): Additional information (empty in this case).
        """

        # Check if enough time has passed to send the next command
        current_time = time.time()
        print_obs = False

        z = z.flatten()
        assert z.shape[0] == 1, f"Expected z to have 1 values, got {z.shape[0]}"
        obs = None

        current_error = np.inf
        if current_time - self.last_command_time >= self.command_interval:
            print(f"--- In step at time {current_time} ---")
            self.last_command_time = current_time  # Update the last command time
            
            # This is for logging
            if self.object_pose is not None:
                self.track_movement(self.object_pose[:3])

            # Convert action to numpy array if it's a tensor
            if isinstance(action, torch.Tensor):
                action_np = action.detach().cpu().numpy()
            else:
                action_np = np.array(action, dtype=np.float32)

            # Clip all actions to [-1, 1]
            action_np = np.clip(action_np, -1.0, 1.0)
            self.get_end_effector_position()
            source_pos = self.ee_pos
            source_rot = self.ee_quat
            delta = action_np[:2]

            print(f"source_pos: {[round(float(x), 3) for x in source_pos]}, source_rot: {np.round(source_rot, 3).tolist()}")
            target_pos, target_rot = self.apply_delta_xy_pose(source_pos, source_rot, delta)
            print(f"target_pos: {[round(float(x), 3) for x in target_pos]}, target_rot: {np.round(target_rot, 3).tolist()}")
            EE_Z_MIN = 0.005 + 0.195
            if target_pos[2] < EE_Z_MIN:
                target_pos[2] = EE_Z_MIN
                print(f"{bcolors.WARNING}!!!! Z value too low. Setting to {EE_Z_MIN}{bcolors.ENDC}")
            
            # Only update prev action if we move ee
            self.prev_actions = action_np
            self.send_ee_pose(target_pos, target_rot)
            self.object_pose = None # clear observation so we can get a new one after sending the action
            
            # Wait for new observation after sending action
            while self.object_pose is None:
                continue

            obs = self.get_observation(print_obs=False, update_history=True)

            print_obs = True

            obs_np = np.array(obs, dtype=np.float32)

            if self.is_rma:
                # Do an assert to ensure obs is exactly 18 + 18 * self._history_len + 2 values
                assert obs_np.shape[0] == self.policy_obs_dim * (self._history_len + 1) + self.num_physics_props, \
                    f"Expected {self.policy_obs_dim * (self._history_len + 1) + self.num_physics_props} values, got {obs_np.shape[0]}"
        
                # Ordering is [curr obs (18), obs history (18 * history_len), theta_sim (2)]
                obs_curr = [obs_np[:self.policy_obs_dim]]  # Ensure we only take the first 18 values

                # Next 18 * 5 values are history (t-1 to t-5)
                start = self.policy_obs_dim
                end = self.policy_obs_dim * (self._history_len + 1)
                obs_history = obs_np[start:end].reshape(self._history_len, self.policy_obs_dim)

                # Log the step
                current_error = self.logger.log_step(
                    object_pose=self.object_pose,
                    ee_pose=self.ee_pos,
                    action=action_np,
                    obs_curr=obs_curr,
                    obs_history=obs_history,
                    theta_vlm=self.theta_vlm,
                    z=z,
                    sigma_vlm=self.sigma_vlm,
                    theta_ens=getattr(self, 'theta_ens', None),
                    sigma_ens=getattr(self, 'sigma_ens', None)
                )
            else:
                current_error = self.logger.log_step(
                    object_pose=self.object_pose,
                    ee_pose=self.ee_pos,
                    action=action_np,
                    obs_curr=[obs_np],
                    obs_history=None,
                    theta_vlm=self.theta_vlm,
                    z=z,
                    sigma_vlm=self.sigma_vlm,
                    theta_ens=getattr(self, 'theta_ens', None),
                    sigma_ens=getattr(self, 'sigma_ens', None)
                )
        else:
            # Just get observation so we can compute reward and done
            obs = self.get_observation(print_obs=False, update_history=False)

        reward = self.compute_reward(obs)
        done = self.compute_done(obs)

        # Check if we should print metrics
        metrics = self.check_stationary()

        if (metrics is not None and current_error < 0.3) or done: # or self.user_requested_exit:
            metrics = self.logger.finalize_episode(
                # Let DataLogger determine success based on both errors
                policy_full_path=self.policy_path,
                last_movement_time=self.last_movement_time,
                theta_vlm=getattr(self, 'theta_vlm', None),
                sigma_vlm=getattr(self, 'sigma_vlm', None),
                theta_ens=getattr(self, 'theta_ens', None),
                sigma_ens=getattr(self, 'sigma_ens', None)
            )

            print(f"\n{bcolors.OKGREEN}Episode Metrics: "
                f"Success: {metrics.success} | "
                f"Position Error: {metrics.final_position_error:.4f} | "
                f"Orientation Error: {metrics.final_orientation_error:.2f} | "
                f"Time: {metrics.duration:.1f} {bcolors.ENDC}\n")
        
            done = True

        return obs, reward, done, {}

    def track_movement(self, current_position):
        """Track position history and movement timing"""
        now = time.time()
        
        # Store position with timestamp
        self.position_history.append((now, np.array(current_position.copy())))
        
        # Keep only last 50 samples (~5 seconds at 10Hz)
        self.position_history = self.position_history[-50:]
        
        # Update last movement time if significant motion detected
        if len(self.position_history) > 1:
            _, prev_pos = self.position_history[-2]
            movement = np.linalg.norm(current_position - prev_pos)
            if movement > self.stationary_threshold:
                self.last_movement_time = now

    def check_stationary(self):
        """Check if block has been stationary long enough"""
        stationary_time = time.time() - self.last_movement_time
        if stationary_time >= self.stationary_duration:
            # Calculate final error
            target_position = self.target_object_poses[:3]
            current_position = self.object_pose[:3]
            position_error = np.linalg.norm(current_position - target_position)
            
            # Calculate total time
            total_time = time.time() - self.episode_start_time - stationary_time
            
            return {
                'error': round(position_error, 4),
                'time': round(total_time, 1)
            }
        return None

    def send_ee_pose(self, target_pos_np, target_rot_np, speed=300):
        r = R.from_quat(np.concatenate([target_rot_np[1:], target_rot_np[:1]]))  # wxyz -> xyzw

        roll, pitch, yaw = r.as_euler('xyz', degrees=True)

        x, y, z = target_pos_np

        # SETTING EE Z AND ORIENTATION EXPLICITLY FOR PUSHING TASK
        # Set EE pose so that z is at 2cm and EE is pointing straight down
        z = (0.015 + 0.195)  # Fixed z height + EE offset
        roll, pitch, yaw = 0.0, 180.0, 0.0

        # Constrain the x and y values
        # x should not be less than 0.05m and more than 0.45m
        # y should not be less than -0.4m and more than 0.4m
        # If not in this range, print a warning and use the previous value
        if x < 0.07 or x > 0.6:
            # Print what out of bounds value is
            print(f"{bcolors.WARNING}!!!!! X value out of bounds !!!!{bcolors.ENDC}")
            print('out of bounds x:', x)
            x = self.ee_pos[0]
        
        if y < -0.55 or y > 0.45:
            print(f"{bcolors.WARNING}!!!!! Y value out of bounds !!!!{bcolors.ENDC}")
            print('out of bounds y:', y)
            y = self.ee_pos[1]

        self.arm.set_position(
            x=x * 1000,  # Convert to mm
            y=y * 1000,  # Convert to mm
            z=z * 1000,  # Convert to mm
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            speed=speed,    # Speed in mm/s
            wait=True,
            is_radian=False,
            radius=0.0,
            mvacc=3000,
            relative=False,
            motion_type=0
        )

        if self.object_pose is not None:
            print(f"ESTIMATED OBJECT POSE: {[round(float(x), 3) for x in self.object_pose]}")
        print(f"SENT EE POSITION: {[round(float(x), 3) for x in [x, y, z]]}, SENT EE ORIENTATION: {[round(float(x), 3) for x in [roll, pitch, yaw]]} with speed: {speed} mm/s")

    def get_end_effector_position(self):
        """
        In the xArm-Python-SDK, the Cartesian position is defined as x, y, z, roll, pitch, yaw.
        The unit for distance is millimeters (mm), and the default angle representation is degrees (°).
        """
        pose = self.arm.get_position(is_radian=False)
        pos = [pose[1][0] / 1000.0, pose[1][1] / 1000.0, pose[1][2] / 1000.0]  # mm to m
        r = R.from_euler('xyz', [pose[1][3], pose[1][4], pose[1][5]], degrees=True)
        quat = r.as_quat(scalar_first=True)  # [w, x, y, z]

        self.ee_pos = pos
        self.ee_quat = quat

        return pos, quat

    def apply_delta_xy_pose(
        self,
        source_pos: np.ndarray,
        source_rot: np.ndarray,
        delta_xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply a delta XY action to the current end-effector pose."""
        ACTION_SCALE = 0.0
        if USE_HAMMER:
            ACTION_SCALE = 0.05
        else:
            ACTION_SCALE = 0.03
        delta_scaled = delta_xy * ACTION_SCALE
        dx, dy = delta_scaled
        print(f"delta_scaled: {[round(float(x), 3) for x in delta_scaled]}")

        # Position update is straightforward
        target_pos = source_pos + np.array([dx, dy, 0], dtype=float)

        return target_pos, source_rot

    def get_observation(self, print_obs=True, update_history=True):
        object_pose = self.get_observation_mocap()

        if math.fabs(object_pose[0]) < 0.6 and math.fabs(object_pose[1]) < 0.4 and math.fabs(object_pose[2]) < 0.2:
            self.object_pose = object_pose
        else:
            print(f"{bcolors.WARNING}!!!!! Object pose out of bounds. Using previous pose. !!!!{bcolors.ENDC}")

        self.get_end_effector_position()
        ee_pos = np.array(self.ee_pos, dtype=np.float32)
        ee_quat = np.array(self.ee_quat, dtype=np.float32)

        com_value = self.com_value
        sigma = self.sigma_value

        self.theta_vlm = np.array([com_value], dtype=np.float32)

        # For VLM blending: estimate uncertainty (from VLM)
        self.sigma_vlm = np.array([sigma], dtype=np.float32)  # Lower = more confident

        # Flatten the observation into a single array
        full_obs = None
        
        # Using is_rma to determine if we are using RMA or not
        if self.is_rma == False:
            # Non-RMA
            full_obs = [
                self.object_pose.flatten(),  # Object pose embeddings
                self.target_object_poses.flatten(),  # Target object positions
                self.prev_actions.flatten(),  # Previous actions
                ee_pos[:2].flatten(),
                com_value * np.ones(1, dtype=np.float32),  # Center of mass
            ]
            # Print with clean formatting
            print("Observation: [")
            for arr in full_obs:
                # Convert numpy floats to Python floats and round to 4 decimal places
                rounded = [round(float(x), 4) for x in arr]
                print(f"    {rounded},")
            print("]")
            
        else:
            # === RMA observation (single timestep) ===
            obs = np.concatenate([
                self.object_pose.flatten(),          # 7
                self.target_object_poses.flatten(),  # 7
                self.prev_actions.flatten(),         # 2
                ee_pos[:2].flatten(),                # 2 (only x, y for now)
            ]) # --> 18-D

            # Extract t-1 to t-5 (in reverse order from obs_history)
            past_obs = self.obs_history[:-1][::-1]   # [t-1, t-2, ..., t-5]
            obs_history_flat = past_obs.flatten()    # shape: (5 * 18,)

            # Construct full observation based on deployment mode using configuration dimensions
            obs_dim = self.encoder_cfg.obs_dim
            history_len = self.encoder_cfg.history_len
            decoder_size = self.encoder_cfg.decoder_size
            vlm_obs_size = self.encoder_cfg.vlm_obs_size if self.encoder_cfg.use_vlm_blending else 0
            
            # Validate dimensions
            expected_obs_size = obs_dim
            expected_history_size = history_len * obs_dim
            assert obs.shape[0] == expected_obs_size, f"Obs size mismatch: {obs.shape[0]} != {expected_obs_size}"
            assert obs_history_flat.shape[0] == expected_history_size, f"History size mismatch: {obs_history_flat.shape[0]} != {expected_history_size}"
            
            if self.use_ensemble and self.use_vlm_blending:
                # Ensemble + VLM blending mode: include theta_sim, theta_vlm, sigma_vlm
                if not hasattr(self, 'theta_vlm') or not hasattr(self, 'sigma_vlm'):
                    raise RuntimeError("VLM blending enabled but VLM arrays not initialized. Call set_vlm_inputs() first.")
                
                theta_sim = np.zeros(decoder_size, dtype=np.float32)  # Physics sim placeholder
                full_obs = np.concatenate([obs, obs_history_flat, theta_sim, self.theta_vlm, self.sigma_vlm])
                expected_total = expected_obs_size + expected_history_size + decoder_size + vlm_obs_size
                
            elif self.use_ensemble:
                # Ensemble only mode: include theta_sim placeholder
                theta_sim = np.zeros(decoder_size, dtype=np.float32)  # Physics sim placeholder
                full_obs = np.concatenate([obs, obs_history_flat, theta_sim])
                expected_total = expected_obs_size + expected_history_size + decoder_size
                
            else:
                # Standard RMA mode: just theta_vlm (which acts as the physics parameter)
                if not hasattr(self, 'theta_vlm'):
                    raise RuntimeError("Standard RMA mode requires theta_vlm. Call set_vlm_inputs() first.")
                full_obs = np.concatenate([obs, obs_history_flat, self.theta_vlm])
                expected_total = expected_obs_size + expected_history_size + self.theta_vlm.shape[0]
            
            # Final validation
            if full_obs.shape[0] != expected_total:
                raise ValueError(f"Final obs shape mismatch: {full_obs.shape[0]} != {expected_total}")

            # === Update history buffer ===
            if update_history:
                self.obs_history[:-1] = self.obs_history[1:]  # shift left
                self.obs_history[-1] = obs  # insert current obs as newest (t)

        print(f"Previous actions: {self.prev_actions}")

        if print_obs:
            print(f"Observed EE position: {ee_pos}")
            print(f"Observed EE quaternion: {ee_quat}")

        if self.is_rma == False:
            # For Non-RMA
            # Concatenate all parts of the observation
            full_obs = np.concatenate(full_obs)

        full_obs = np.clip(full_obs, -5.0, 5.0)
        return full_obs

    def set_vlm_inputs(self, theta_vlm: float, sigma_vlm: float):
        """Set VLM inputs for deployment (called once at initialization).
        
        Args:
            theta_vlm: VLM estimate for the physics parameter (e.g., friction, COM)
            sigma_vlm: VLM uncertainty estimate (lower = more confident)
        """
        print(f"[VLM] Before: theta_vlm={self.theta_vlm}, sigma_vlm={self.sigma_vlm}")
        self.theta_vlm = np.array([theta_vlm], dtype=np.float32)
        self.sigma_vlm = np.array([sigma_vlm], dtype=np.float32) 
        print(f"[VLM] After: theta_vlm={self.theta_vlm}, sigma_vlm={self.sigma_vlm}")
        print(f"[VLM] Set VLM inputs: theta_vlm={theta_vlm:.4f}, sigma_vlm={sigma_vlm:.4f}")
    
    def set_ensemble_stats(self, theta_ens: np.ndarray, sigma_ens: np.ndarray):
        """Set ensemble statistics for logging.
        
        Args:
            theta_ens: Mean prediction from ensemble
            sigma_ens: Standard deviation of ensemble predictions
        """
        self.theta_ens = theta_ens
        self.sigma_ens = sigma_ens
    
    def quat_yaw_only_wxyz_from_xyzw(self,q_xyzw: np.ndarray) -> np.ndarray:
        """ROS gives (x,y,z,w). Return a yaw-only quaternion in (w,x,y,z)."""
        # normalize input
        q_xyzw = q_xyzw / np.linalg.norm(q_xyzw)
        # convert to rotation
        R_in = R.from_quat(q_xyzw)  # xyzw
        # extract yaw from ZYX (yaw, pitch, roll); returns [z, y, x]
        yaw, pitch, roll = R_in.as_euler('zyx', degrees=False)
        # rebuild pure-yaw quaternion (wxyz)
        half = 0.5 * yaw
        q_wxyz = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
        # enforce hemisphere (w >= 0) for continuity
        if q_wxyz[0] < 0:
            q_wxyz = -q_wxyz
        return q_wxyz
    
    def mocap_callback(self, msg):
        """
        Callback function for mocap subscription.
        Updates self.object_pose when new transform data arrives.
        """
        try:
            # Extract position
            pos = np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z
            ])

            # Mocap-to-robot coordinate offsets (calibrated)
            if USE_HAMMER:
                pos += [-0.7886 + 0.075 + 0.15, 1.4185, -0.8966 + 0.04]
            else:
                pos += [-0.7364 + 0.175, 1.4172, -0.8932 + 0.04]

            pos[2] = 0.04  # Fix z to table height

            # Extract orientation (quaternion)
            q_xyzw = np.array([
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w
            ], dtype=float)

            corrected_orientation_wxyz = self.quat_yaw_only_wxyz_from_xyzw(q_xyzw)

            self.object_pose = np.concatenate((pos, corrected_orientation_wxyz)).astype(np.float32)

        except Exception as e:
            print(f"{bcolors.WARNING}Failed to process mocap data: {e}{bcolors.ENDC}")

    def get_observation_mocap(self):
        """
        Fetch object pose from the latest mocap data.
        Returns:
            np.ndarray: Object pose [x, y, z, qw, qx, qy, qz]
        """
        if self.object_pose is not None:
            return self.object_pose
        else:
            print(f"{bcolors.WARNING}No mocap data received yet. Using default pose.{bcolors.ENDC}")
            return None

    def compute_reward(self, obs):
        """
        Reward is irrelevant in real-world inference
        """
        return 0.0

    def compute_done(self, obs):
        """
        Check if episode should end due to timeout or success.
        Returns True if:
        1. 200 seconds have passed since episode start (failure), OR
        2. Success criteria met for 2 consecutive seconds (success)
        """

        if not USE_HAMMER:
            return False
        
        current_time = time.time()
        elapsed_time = current_time - self.episode_start_time
        
        # Timeout after 200 seconds
        if elapsed_time >= 200.0:
            print(f"{bcolors.WARNING}Episode timed out after {elapsed_time:.1f} seconds - marking as failure{bcolors.ENDC}")
            return True
        
        # Check success criteria using data_logger's error computation
        try:
            pos_error_m, orient_error_deg = self.logger._get_final_errors()
            
            if pos_error_m != np.inf and orient_error_deg != np.inf:
                # Convert position error to cm for display
                pos_error_cm = pos_error_m * 100.0
                
                # Success criteria: <3cm position AND <10° orientation (same as data_logger thresholds)
                position_success = pos_error_m < self.logger.POSITION_THRESHOLD  # 0.03m (3cm)
                orientation_success = orient_error_deg < self.logger.ORIENTATION_THRESHOLD  # 10 degrees
                
                if position_success and orientation_success:
                    # Success criteria met
                    if self.success_start_time is None:
                        # First time meeting criteria
                        self.success_start_time = current_time
                        print(f"{bcolors.OKGREEN}Success criteria met! Position: {pos_error_cm:.1f}cm, Orientation: {orient_error_deg:.1f}°{bcolors.ENDC}")
                        print(f"{bcolors.OKGREEN}Confirming success for {self.success_confirmation_duration} seconds...{bcolors.ENDC}")
                    elif current_time - self.success_start_time >= self.success_confirmation_duration:
                        # Criteria met for required duration
                        print(f"{bcolors.OKGREEN}SUCCESS! Criteria maintained for {self.success_confirmation_duration} seconds{bcolors.ENDC}")
                        print(f"{bcolors.OKGREEN}Final errors - Position: {pos_error_cm:.1f}cm, Orientation: {orient_error_deg:.1f}°{bcolors.ENDC}")
                        return True
                else:
                    # Criteria not met, reset timer
                    if self.success_start_time is not None:
                        print(f"{bcolors.WARNING}Success criteria lost. Position: {pos_error_cm:.1f}cm, Orientation: {orient_error_deg:.1f}°{bcolors.ENDC}")
                    self.success_start_time = None
        except Exception as e:
            # If error computation fails, don't end episode early
            pass
            
        return False
