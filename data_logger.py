import os
import time
import csv
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
import numpy as np
from scipy.spatial.transform import Rotation as R
from rl_games.algos_torch.encoders_cfg import USE_HAMMER

@dataclass
class EpisodeMetrics:
    success: bool = False
    duration: float = 0.0
    final_position_error: float = 0.0     # m
    final_orientation_error: float = 0.0  # deg

class DataLogger:
    POSITION_THRESHOLD = 0.03  # 3cm
    ORIENTATION_THRESHOLD = 10.0  # degrees

    def __init__(self, log_dir: str = "real_world_logs"):
        self.log_dir = os.path.expanduser(log_dir)
        self.current_episode: Optional[float] = None
        self.file_handle = None
        self.csv_writer = None
        self.metrics = EpisodeMetrics()
        
        os.makedirs(self.log_dir, exist_ok=True)

    def start_episode(self, target_pose: np.ndarray, model_config: str = None, tblock_deg: float = 0.0) -> None:
        """Initialize new episode logging"""
        self.current_episode = time.time()
        self.metrics = EpisodeMetrics()
        self.model_config = model_config
        self.tblock_deg = tblock_deg
        
        self.episode_id = datetime.now().strftime('%Y%m%d-%H%M%S')
        filename = f"episode_{self.episode_id}.csv"

        filepath = os.path.join(self.log_dir, filename)
        self.file_handle = open(filepath, 'w', newline='')
        self.csv_writer = csv.writer(self.file_handle)
        
        # Write header
        self.csv_writer.writerow([
            'timestamp', 'episode_time',
            'obj_x', 'obj_y', 'obj_z', 'obj_qw', 'obj_qx', 'obj_qy', 'obj_qz',
            'target_x', 'target_y', 'target_z', 'target_qw', 'target_qx', 'target_qy', 'target_qz',
            'ee_x', 'ee_y', 'ee_z',
            'action_x', 'action_y',
            'obs_t', 'obs_t-1', 'obs_t-2', 'obs_t-3', 'obs_t-4', 'obs_t-5', 
            'obs_t-6', 'obs_t-7', 'obs_t-8', 'obs_t-9', 'obs_t-10', ### TODO make this cleaner
            'theta_vlm', 'sigma_vlm',
            'theta_ens', 'sigma_ens',
            'z_1', #'z_2', 'z_3', 'z_4'
            #, 'z_5', 'z_6', 'z_7', 'z_8'
        ])
        
        # Store target pose reference
        self.target_pose = target_pose.copy()

    def log_step(
        self,
        object_pose: np.ndarray,
        ee_pose: np.ndarray,
        action: np.ndarray,
        obs_curr: np.ndarray,
        obs_history: np.ndarray,
        theta_vlm: np.ndarray,
        z: np.ndarray,
        sigma_vlm: Optional[np.ndarray] = None,
        theta_ens: Optional[np.ndarray] = None,
        sigma_ens: Optional[np.ndarray] = None
    ) -> float:
        """Log a single timestep, returns current error"""
        timestamp = time.time()
        episode_time = timestamp - self.current_episode
        current_error = np.linalg.norm(object_pose[:3] - self.target_pose[:3])

        if theta_vlm is None:
            theta_vlm = np.zeros(1)

        if sigma_vlm is None:
            sigma_vlm = np.zeros(1)
            
        if theta_ens is None:
            theta_ens = np.zeros(1)
            
        if sigma_ens is None:
            sigma_ens = np.zeros(1)

        if obs_history is None:
            obs_history = np.zeros(10)
        
        # Write to CSV
        self.csv_writer.writerow([
            timestamp,
            episode_time,
            *np.round(object_pose, 5),
            *np.round(self.target_pose, 5),
            *np.round(ee_pose[:3], 5),
            *np.round(action, 5),
            *np.round(obs_curr, 5),
            *np.round(obs_history, 5),
            *np.round(theta_vlm, 5),
            np.round(sigma_vlm, 5).item() if sigma_vlm.size == 1 else np.round(sigma_vlm, 5),
            np.round(theta_ens, 5).item() if theta_ens.size == 1 else np.round(theta_ens, 5), 
            np.round(sigma_ens, 5).item() if sigma_ens.size == 1 else np.round(sigma_ens, 5),
            *np.round(z, 5),
        ])

        self.file_handle.flush()
        
        return current_error

    def finalize_episode(self, policy_full_path: str, 
                        last_movement_time: float,
                        theta_vlm: np.ndarray = None,
                        sigma_vlm: np.ndarray = None,
                        theta_ens: np.ndarray = None,
                        sigma_ens: np.ndarray = None) -> EpisodeMetrics:
        """Complete episode logging"""
        self.metrics.duration = last_movement_time - self.current_episode
        
        # Get both errors
        pos_err, orient_err = self._get_final_errors()
        self.metrics.final_position_error = pos_err
        self.metrics.final_orientation_error = orient_err
        
        # Update success criteria
        self.metrics.success = (pos_err < self.POSITION_THRESHOLD) and \
                      (orient_err < self.ORIENTATION_THRESHOLD)
        
        policy_name = os.path.basename(policy_full_path)

        # Write summary with both metrics
        summary_path = os.path.join(self.log_dir, f"episode_{self.episode_id}_summary.txt")
        with open(summary_path, "w") as f:
            f.write(f"Policy: {policy_name}\n")
            f.write(f"Full policy path: {policy_full_path}\n")
            f.write(f"Model Config: {getattr(self, 'model_config', 'Unknown')}\n")

            if USE_HAMMER:
                f.write(f"Hammer Initial Yaw Angle: {getattr(self, 'tblock_deg', 0.0):.1f}°\n")
            else:
                f.write(f"T-Block Initial Yaw Angle: {getattr(self, 'tblock_deg', 0.0):.1f}°\n")
            
            # Add COM and sigma values based on model configuration
            model_config = getattr(self, 'model_config', 'Unknown')
            
            # Only log theta_vlm for policies that use it as input (not DR or RMA phase 2 only)
            if model_config in ["rma_phase1", "rma_phase2_vlm", "rma_phase2_ensemble"] and theta_vlm is not None:
                theta_vlm_val = theta_vlm.item() if theta_vlm.size == 1 else theta_vlm[0]
                f.write(f"COM Value (theta_vlm): {theta_vlm_val:.4f}\n")
            
            # Only log sigma_vlm for ensemble cases
            if model_config == "rma_phase2_ensemble" and sigma_vlm is not None:
                sigma_vlm_val = sigma_vlm.item() if sigma_vlm.size == 1 else sigma_vlm[0]
                f.write(f"VLM Uncertainty (sigma_vlm): {sigma_vlm_val:.4f}\n")
                
            # Don't log theta_ens and sigma_ens since they change over time
            
            f.write(f"Timestamp: {datetime.fromtimestamp(self.current_episode)}\n")
            f.write(f"Success: {self.metrics.success}\n")
            f.write(f"Duration: {self.metrics.duration:.2f}s\n")
            f.write(f"Final Position Error: {self.metrics.final_position_error:.4f}m\n")
            f.write(f"Final Orientation Error: {self.metrics.final_orientation_error:.2f}°\n")
            f.write("Notes:\n")

        self.file_handle.flush()
        self.file_handle.close()
        return self.metrics


    def _get_final_errors(self) -> tuple[float, float]:
        """Get final position and orientation errors"""
        if self.file_handle.closed:
            print("WARNING: File handle closed. Using fallback errors.")
            return (np.inf, np.inf)

        with open(self.file_handle.name, 'r') as f:
            lines = list(csv.reader(f))
            if len(lines) <= 1:
                return (np.inf, np.inf)
            last_line = lines[-1]

        # Position error
        last_obj_pos = list(map(float, last_line[2:5]))
        position_error = np.linalg.norm(last_obj_pos - self.target_pose[:3])

        # Orientation error calculation
        obj_quat = list(map(float, last_line[5:9]))  # [qw, qx, qy, qz]
        target_quat = self.target_pose[3:7]          # [qw, qx, qy, qz]

        # Normalize quaternions
        obj_quat /= np.linalg.norm(obj_quat)
        target_quat /= np.linalg.norm(target_quat)

        # Convert to scipy format [x, y, z, w]
        r_obj = R.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]])
        r_target = R.from_quat([target_quat[1], target_quat[2], target_quat[3], target_quat[0]])

        # Compute relative rotation from target to actual
        r_rel = r_obj.inv() * r_target

        yaw_error = r_rel.as_euler('xyz', degrees=True)[2]
        diff = abs(yaw_error)

        # Handle wrap-around
        orientation_error = min(diff, 360 - diff)  # Always gets smallest angle

        return (position_error, orientation_error)

class ThrottledLogger:
    def __init__(self, node, interval_sec=1.0):
        self.node = node
        self.interval = interval_sec
        self.last_time = {}

    def warn(self, key: str, msg: str):
        now = time.time()
        if key not in self.last_time or now - self.last_time[key] >= self.interval:
            # self.node.get_logger().warn(msg)
            print(f"WARNING: {msg}")
            self.last_time[key] = now