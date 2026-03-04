#!/usr/bin/env python3
"""
Standalone logging script for diffusion policy baseline comparison.
Logs data in the same format as RMA policy for fair comparison.

Usage:
    python diffusion_policy_logger.py --log_dir /path/to/logs --episode_id 1

This script should be run alongside the diffusion policy execution.
It will create CSV logs and success.txt files matching the RMA format.
"""

import argparse
import csv
import os
import time
import threading
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import datetime

# Try to import scipy for orientation calculations (matching data_logger.py)
try:
    from scipy.spatial.transform import Rotation as R
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[WARNING] scipy not available. Orientation error calculation will use fallback method.")

# ROS imports
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from geometry_msgs.msg import PoseStamped
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    print("[WARNING] ROS libraries not available. Mocap subscription will not work.")

# Add rl_games to path to import encoder config
sys.path.append('/home/maggiewang/Workspace/rl_games_isaacsim')
from rl_games.algos_torch.encoders_cfg import USE_HAMMER

try:
    import pygame
    KEYBOARD_AVAILABLE = True
    pygame.init()
    pygame.display.set_mode((1, 1))  # Minimal display for key events
except ImportError:
    KEYBOARD_AVAILABLE = False
    print("[WARNING] pygame library not available. Install with: pip install pygame")
    print("[WARNING] Manual failure logging with 'f' key will not work.")


class DiffusionPolicyLogger(Node if ROS_AVAILABLE else object):
    def __init__(self, log_dir: str, episode_id: int = 1, initial_yaw: float = None, require_mocap_data: bool = True, target_pose: List[float] = None):
        # Initialize ROS node if available
        if ROS_AVAILABLE:
            super().__init__('diffusion_policy_logger')
        
        self.log_dir = Path(log_dir)
        self.episode_id = episode_id
        self.initial_yaw = initial_yaw
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamped subdirectory
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.log_dir / f"diffusion_policy_{self.timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Manual failure control
        self.manual_failure = False
        self.episode_stopped = False
        
        # Mocap data storage
        self.latest_raw_mocap = None
        self.latest_robot_pose = None
        self.last_mocap_time = None
        self.last_robot_pose_time = None
        
        # Error checking parameters
        self.mocap_timeout = 5.0  # seconds - throw error if no mocap data for this long (increased for 30Hz data)
        self.require_mocap_data = require_mocap_data  # Set to False to disable mocap requirement
        self.mocap_data_received = False
        self.robot_pose_data_received = False
        
        # Episode completion flag for single-episode mode
        self._episode_completed = False
        
        # Episode completion detection (matching real_env.py and data_logger.py)
        self.position_history = []  # Store recent object positions for movement detection
        self.movement_history_length = 10  # Number of recent positions to track
        self.stationary_threshold = 0.005  # 0.5cm movement threshold (matching real_env.py)
        self.stationary_duration = 10.0  # 10 seconds of stillness (matching real_env.py update)
        self.min_episode_duration = 10.0  # Minimum episode duration before stationary detection kicks in
        self.last_movement_time = None  # Track when object last moved significantly
        
        # Success thresholds (matching data_logger.py)
        self.POSITION_THRESHOLD = 0.03  # 3cm for position success
        self.ORIENTATION_THRESHOLD = 10.0  # 10 degrees for orientation success
        self.episode_start_time = None
        
        # Target pose for standalone mode
        self.target_pose = target_pose or [0.3, -0.2, 0.04, 1.0, 0.0, 0.0, 0.0]
        
        # Data storage
        self.episode_data = []
        self.current_episode = {
            'step': 0,
            'object_poses': [],
            'target_poses': [],
            'ee_positions': [],
            'timestamps': [],
            'actions': [],
            'success': False,
            'episode_length': 0.0,
            'manual_failure': False
        }
        
        # CSV file setup with timestamp
        self.csv_path = self.run_dir / f"diffusion_policy_logs_{self.timestamp}.csv"
        self.success_path = self.run_dir / f"success_{self.timestamp}.txt"
        
        # Initialize CSV with header
        self._init_csv()
        
        # Setup keyboard listener if available
        self._setup_keyboard_listener()
        
        # Setup mocap subscription if ROS is available
        self._setup_mocap_subscription()
        
        print(f"[DiffusionLogger] Logging to: {self.run_dir}")
        if self.initial_yaw is not None:
            print(f"[DiffusionLogger] Initial yaw angle: {self.initial_yaw:.3f} radians ({self.initial_yaw * 180/3.14159:.1f} degrees)")
        if KEYBOARD_AVAILABLE:
            print(f"[DiffusionLogger] Press 'f' key to manually mark current episode as failed")
        if ROS_AVAILABLE:
            print(f"[DiffusionLogger] Mocap subscription initialized")
            
        # Wait for initial mocap data
        if ROS_AVAILABLE and self.require_mocap_data:
            try:
                self.wait_for_mocap_data(timeout=10.0)
            except RuntimeError as e:
                print(f"[ERROR] Failed to initialize mocap data: {e}")
                print("[ERROR] Set require_mocap_data=False in constructor to disable mocap requirement")
                raise
        
        # Start the first episode
        self.start_episode()
    
    def _init_csv(self):
        """Initialize CSV file with header matching RMA format."""
        header = [
            'episode_id', 'step', 'timestamp',
            # Object pose (7D: x, y, z, qw, qx, qy, qz)
            'obj_x', 'obj_y', 'obj_z', 'obj_qw', 'obj_qx', 'obj_qy', 'obj_qz',
            # Raw mocap pose (before offset, 7D: x, y, z, qw, qx, qy, qz)
            'raw_mocap_x', 'raw_mocap_y', 'raw_mocap_z', 'raw_mocap_qw', 'raw_mocap_qx', 'raw_mocap_qy', 'raw_mocap_qz',
            # Robot pose (7D: x, y, z, qw, qx, qy, qz)
            'robot_x', 'robot_y', 'robot_z', 'robot_qw', 'robot_qx', 'robot_qy', 'robot_qz',
            # Target pose (7D: x, y, z, qw, qx, qy, qz)  
            'target_x', 'target_y', 'target_z', 'target_qw', 'target_qx', 'target_qy', 'target_qz',
            # EE position (2D: x, y)
            'ee_x', 'ee_y',
            # Action (2D: x, y)
            'action_x', 'action_y',
            # Initial yaw
            'initial_yaw',
            # Success flag
            'success'
        ]
        
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
    
    def _setup_keyboard_listener(self):
        """Setup keyboard listener for manual failure detection."""
        if not KEYBOARD_AVAILABLE:
            return
        
        print("[INFO] Pygame keyboard listener initialized - press 'f' during execution to mark failure")
    
    def _setup_mocap_subscription(self):
        """Setup mocap ROS subscription if available."""
        if not ROS_AVAILABLE:
            return
        
        # Use best effort QoS to match the publisher's QoS settings
        qos_profile = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, depth=10)
        
        # Object mocap subscription
        mocap_name = '/vrpn_mocap/hammer_maggie/pose' if USE_HAMMER else '/vrpn_mocap/tblock_final/pose'
        self.mocap_subscription = self.create_subscription(
            PoseStamped,
            mocap_name,
            self.mocap_callback,
            qos_profile)
        self.mocap_subscription  # prevent unused variable warning
        
        # Robot pose mocap subscription
        self.robot_pose_subscription = self.create_subscription(
            PoseStamped,
            'robot_pose',
            self.robot_pose_callback,
            qos_profile)
        self.robot_pose_subscription  # prevent unused variable warning
    
    def mocap_callback(self, msg):
        """Callback for mocap pose messages."""
        try:
            # Extract pose from ROS message
            pose = msg.pose
            raw_mocap = [
                pose.position.x,
                pose.position.y, 
                pose.position.z,
                pose.orientation.w,
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z
            ]
            
            # Validate mocap data
            if any(abs(val) > 100.0 for val in raw_mocap[:3]):  # Position sanity check
                raise ValueError(f"Mocap position out of reasonable range: {raw_mocap[:3]}")
            
            if abs(np.linalg.norm(raw_mocap[3:]) - 1.0) > 0.1:  # Quaternion sanity check
                raise ValueError(f"Invalid quaternion (not normalized): {raw_mocap[3:]}")
            
            # Store latest raw mocap data
            self.latest_raw_mocap = raw_mocap
            self.last_mocap_time = time.time()
            self.mocap_data_received = True
            
        except Exception as e:
            print(f"[ERROR] Mocap callback failed: {e}")
            raise
    
    def robot_pose_callback(self, msg):
        """Callback for robot pose messages."""
        try:
            # Extract pose from ROS message
            pose = msg.pose
            robot_pose = [
                pose.position.x,
                pose.position.y, 
                pose.position.z,
                pose.orientation.w,
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z
            ]
            
            # Validate robot pose data
            if any(abs(val) > 100.0 for val in robot_pose[:3]):  # Position sanity check
                raise ValueError(f"Robot pose position out of reasonable range: {robot_pose[:3]}")
            
            if abs(np.linalg.norm(robot_pose[3:]) - 1.0) > 0.1:  # Quaternion sanity check
                raise ValueError(f"Invalid robot quaternion (not normalized): {robot_pose[3:]}")
            
            # Store latest robot pose
            self.latest_robot_pose = robot_pose
            self.last_robot_pose_time = time.time()
            self.robot_pose_data_received = True
            
        except Exception as e:
            print(f"[ERROR] Robot pose callback failed: {e}")
            raise
    
    def apply_mocap_offset(self, raw_mocap_pose: List[float]) -> List[float]:
        """
        Apply mocap coordinate transformation offset like in real_env.py.
        
        Args:
            raw_mocap_pose: Raw mocap pose [x, y, z, qw, qx, qy, qz]
            
        Returns:
            Corrected pose with offset applied [x, y, z, qw, qx, qy, qz]
        """
        # Convert to numpy for easier manipulation
        pos = np.array(raw_mocap_pose[:3])  # x, y, z
        quat = np.array(raw_mocap_pose[3:])  # qw, qx, qy, qz
        
        # Apply offset based on USE_HAMMER flag (from real_env.py mocap_callback)
        if USE_HAMMER:
            ## FOR HAMMER
            pos += [-0.7886 + 0.075 + 0.15, 1.4185, -0.8966 + 0.04]
        else:
            ## FOR T BLOCK
            pos += [-0.7364 + 0.175, 1.4172, -0.8932 + 0.04]
        
        # Set z coordinate explicitly (from real_env.py)
        if USE_HAMMER:
            # For hammer, keep calculated z 
            pass  # Keep the calculated z value
        else:
            # For T BLOCK: Set z to 0.04 explicitly
            pos[2] = 0.04
        
        # Combine position and orientation
        corrected_pose = np.concatenate((pos, quat)).tolist()
        return corrected_pose
    
    def _check_mocap_data_freshness(self):
        """Check if mocap data is fresh and throw errors if stale or missing."""
        current_time = time.time()
        
        if not ROS_AVAILABLE:
            if self.require_mocap_data:
                print("[WARNING] ROS not available but mocap data is required. Set require_mocap_data=False to disable.")
            return
        
        if self.require_mocap_data:
            # Check if we've ever received mocap data
            if not self.mocap_data_received:
                raise RuntimeError(f"No mocap data received from topic. Check if publisher is running and topic name is correct.")
            
            if not self.robot_pose_data_received:
                raise RuntimeError(f"No robot pose data received from /vrpn_mocap/robot_pose/pose. Check if publisher is running.")
            
            # Check data freshness
            if self.last_mocap_time is not None:
                mocap_age = current_time - self.last_mocap_time
                if mocap_age > self.mocap_timeout:
                    raise RuntimeError(f"Mocap data is stale ({mocap_age:.1f}s old, timeout: {self.mocap_timeout}s). Check mocap system.")
            
            if self.last_robot_pose_time is not None:
                robot_age = current_time - self.last_robot_pose_time
                if robot_age > self.mocap_timeout:
                    raise RuntimeError(f"Robot pose data is stale ({robot_age:.1f}s old, timeout: {self.mocap_timeout}s). Check robot pose system.")
    
    def wait_for_mocap_data(self, timeout: float = 10.0):
        """Wait for initial mocap data with timeout."""
        if not ROS_AVAILABLE or not self.require_mocap_data:
            return
        
        print(f"[DiffusionLogger] Waiting for mocap data (timeout: {timeout}s)...")
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            
            if self.mocap_data_received and self.robot_pose_data_received:
                print(f"[DiffusionLogger] Mocap data received successfully!")
                return
        
        if self.require_mocap_data:
            missing = []
            if not self.mocap_data_received:
                missing.append("object mocap")
            if not self.robot_pose_data_received:
                missing.append("robot pose")
            raise RuntimeError(f"Timeout waiting for mocap data: {', '.join(missing)} not received after {timeout}s")
    
    def should_stop_episode(self) -> bool:
        """Check if episode should be stopped due to manual failure."""
        # Spin ROS to handle callbacks if available
        if ROS_AVAILABLE:
            try:
                rclpy.spin_once(self, timeout_sec=0.0)
            except Exception as e:
                print(f"[ERROR] ROS spin failed: {e}")
                if self.require_mocap_data:
                    raise RuntimeError(f"ROS communication error: {e}")
        
        if KEYBOARD_AVAILABLE:
            # Check for pygame events
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_f:
                        self.manual_failure = True
                        self.episode_stopped = True
                        print("\n[MANUAL FAILURE] 'f' key pressed - marking episode as failed!")
                        return True
        
        return self.episode_stopped
    
    def _is_object_stationary(self, current_position: List[float], timestamp: float) -> bool:
        """Check if object has been stationary long enough to end episode."""
        current_pos = current_position[:3]
        
        # Add current position to history
        self.position_history.append((current_pos, timestamp))
        
        # Keep only recent positions
        if len(self.position_history) > self.movement_history_length:
            self.position_history.pop(0)
        
        # Need at least 2 positions to check movement
        if len(self.position_history) < 2:
            self.last_movement_time = timestamp  # Initialize
            return False
        
        # Check if object moved significantly compared to recent positions
        has_moved = False
        for pos, _ in self.position_history[:-1]:  # Check against all previous positions
            distance = np.linalg.norm(np.array(pos) - np.array(current_pos))
            if distance > self.stationary_threshold:
                has_moved = True
                break
        
        # Update last movement time
        if has_moved:
            self.last_movement_time = timestamp
            return False
        
        # If we haven't detected movement, check how long since last movement
        if self.last_movement_time is None:
            self.last_movement_time = timestamp
            return False
        
        # Check if enough time has passed since last movement
        time_stationary = timestamp - self.last_movement_time
        return time_stationary >= self.stationary_duration
    
    def _calculate_success(self, object_pose: List[float], target_pose: List[float]) -> bool:
        """Calculate if episode was successful based on final positions (matching data_logger.py logic)."""
        # Manual failure always overrides automatic success detection
        if self.manual_failure:
            return False
        
        # Position error calculation (matching data_logger.py)
        obj_pos = np.array(object_pose[:3])
        target_pos = np.array(target_pose[:3])
        position_error = np.linalg.norm(obj_pos - target_pos)
        
        # Orientation error calculation (matching data_logger.py)
        obj_quat = np.array(object_pose[3:7])  # [qw, qx, qy, qz]
        target_quat = np.array(target_pose[3:7])  # [qw, qx, qy, qz]
        
        # Normalize quaternions
        obj_quat = obj_quat / np.linalg.norm(obj_quat)
        target_quat = target_quat / np.linalg.norm(target_quat)
        
        # Convert to scipy format [x, y, z, w] (matching data_logger.py)
        if SCIPY_AVAILABLE:
            r_obj = R.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]])
            r_target = R.from_quat([target_quat[1], target_quat[2], target_quat[3], target_quat[0]])
            
            # Compute relative rotation from target to actual (matching data_logger.py)
            r_rel = r_obj.inv() * r_target
            
            # Yaw only (matching data_logger.py)
            yaw_error = r_rel.as_euler('xyz', degrees=True)[2]
            diff = abs(yaw_error)
            
            # Handle wrap-around (matching data_logger.py)
            orientation_error = min(diff, 360 - diff)  # Always gets smallest angle
        else:
            # Fallback to simple quaternion distance if scipy not available
            dot_product = np.abs(np.dot(obj_quat, target_quat))
            orientation_error = 2 * np.arccos(np.clip(dot_product, 0, 1)) * 180 / np.pi
        
        # Success criteria (matching data_logger.py exactly)
        return (position_error < self.POSITION_THRESHOLD) and (orientation_error < self.ORIENTATION_THRESHOLD)
    
    def _should_end_episode(self, object_pose: List[float], target_pose: List[float], timestamp: float) -> tuple:
        """
        Check if episode should end and return (should_end, success, reason).
        
        Returns:
            tuple: (should_end: bool, success: bool, reason: str)
        """
        # Check manual failure first
        if self.manual_failure:
            return True, False, "manual_failure"
        
        # Check if object is stationary (but not before minimum episode duration)
        episode_duration = timestamp - (self.episode_start_time or timestamp)
        if episode_duration >= self.min_episode_duration and self._is_object_stationary(object_pose, timestamp):
            success = self._calculate_success(object_pose, target_pose)
            reason = "success" if success else "object_stationary"
            return True, success, reason
        
        return False, False, "continuing"
    
    def reset_manual_failure(self):
        """Reset manual failure flags for next episode."""
        self.manual_failure = False
        self.episode_stopped = False
    
    def log_step(self, 
                 object_pose: List[float], 
                 target_pose: List[float], 
                 ee_position: List[float], 
                 action: List[float],
                 success: bool = False,
                 raw_mocap_pose: Optional[List[float]] = None,
                 robot_pose: Optional[List[float]] = None,
                 timestamp: Optional[float] = None):
        """
        Log a single step of the diffusion policy.
        
        Args:
            object_pose: [x, y, z, qw, qx, qy, qz] - 7D pose (corrected)
            target_pose: [x, y, z, qw, qx, qy, qz] - 7D pose
            ee_position: [x, y] - 2D EE position
            action: [x, y] - 2D action
            success: Success flag for this step
            raw_mocap_pose: [x, y, z, qw, qx, qy, qz] - 7D raw mocap pose (before offset)
            robot_pose: [x, y, z, qw, qx, qy, qz] - 7D robot pose
            timestamp: Optional timestamp (uses current time if None)
            
        Returns:
            bool: True if episode ended, False if continuing
        """
        if timestamp is None:
            timestamp = time.time()
        
        # Check mocap data freshness first (but don't check in standalone mode to avoid errors)
        if not hasattr(self, '_in_standalone_mode'):
            self._check_mocap_data_freshness()
        
        # Validate input dimensions
        assert len(object_pose) == 7, f"Object pose must be 7D, got {len(object_pose)}"
        assert len(target_pose) == 7, f"Target pose must be 7D, got {len(target_pose)}"
        assert len(ee_position) == 2, f"EE position must be 2D, got {len(ee_position)}"
        assert len(action) == 2, f"Action must be 2D, got {len(action)}"
        
        # Use provided raw mocap or latest from ROS subscription
        if raw_mocap_pose is None:
            raw_mocap_pose = self.latest_raw_mocap
        
        # Use provided robot pose or latest from ROS subscription
        if robot_pose is None:
            robot_pose = self.latest_robot_pose
        
        # Validate raw mocap if available
        if raw_mocap_pose is not None:
            assert len(raw_mocap_pose) == 7, f"Raw mocap pose must be 7D, got {len(raw_mocap_pose)}"
        
        # Validate robot pose if available
        if robot_pose is not None:
            assert len(robot_pose) == 7, f"Robot pose must be 7D, got {len(robot_pose)}"
        
        # Ensure we have mocap data when required
        if self.require_mocap_data and ROS_AVAILABLE:
            if raw_mocap_pose is None:
                raise RuntimeError("Raw mocap pose is required but not available. Check mocap system.")
            if robot_pose is None:
                raise RuntimeError("Robot pose is required but not available. Check robot pose system.")
        
        # Check if episode should end BEFORE incrementing step counter and logging
        should_end, episode_success, reason = self._should_end_episode(object_pose, target_pose, timestamp)
        
        # Increment step counter and store in current episode
        self.current_episode['step'] += 1
        self.current_episode['object_poses'].append(object_pose.copy())
        self.current_episode['target_poses'].append(target_pose.copy())
        self.current_episode['ee_positions'].append(ee_position.copy())
        self.current_episode['actions'].append(action.copy())
        self.current_episode['timestamps'].append(timestamp)
        # Note: episode success determined automatically, not from success parameter
        
        # Log to CSV
        row = [
            self.episode_id,
            self.current_episode['step'],
            timestamp,
            *object_pose,  # obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz
            # Raw mocap pose (before offset, 7D: x, y, z, qw, qx, qy, qz)
            *(raw_mocap_pose if raw_mocap_pose is not None else [0.0]*7),  # raw_mocap_x, raw_mocap_y, raw_mocap_z, raw_mocap_qw, raw_mocap_qx, raw_mocap_qy, raw_mocap_qz
            # Robot pose (7D: x, y, z, qw, qx, qy, qz)
            *(robot_pose if robot_pose is not None else [0.0]*7),  # robot_x, robot_y, robot_z, robot_qw, robot_qx, robot_qy, robot_qz
            *target_pose,  # target_x, target_y, target_z, target_qw, target_qx, target_qy, target_qz
            *ee_position,  # ee_x, ee_y
            *action,       # action_x, action_y
            self.initial_yaw if self.initial_yaw is not None else 0.0,  # initial_yaw
            int(episode_success if should_end else False)   # success (0 or 1) - only true on final step if successful
        ]
        
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
        
        # End episode if should_end was determined earlier
        if should_end:
            print(f"[DiffusionLogger] Episode ending - Reason: {reason}, Success: {episode_success}")
            self.end_episode(final_success=episode_success)
            return True  # Signal that episode ended
        
        return False  # Episode continues
    
    def start_episode(self):
        """Start a new episode and reset tracking variables."""
        self.episode_start_time = time.time()
        self.position_history.clear()
        self.last_movement_time = None  # Reset movement tracking
        self.reset_manual_failure()
        print(f"[DiffusionLogger] Starting episode {self.episode_id}")
    
    def end_episode(self, final_success: bool = None):
        """
        End the current episode and log results.
        
        Args:
            final_success: Override success flag for the episode
        """
        # Handle manual failure - always overrides automatic detection
        if self.manual_failure:
            self.current_episode['success'] = False
            self.current_episode['manual_failure'] = True
            print("[MANUAL FAILURE] Episode marked as failed due to 'f' key press")
        elif final_success is not None:
            # Use automatic detection result only if no manual failure
            self.current_episode['success'] = final_success
        
        # Calculate episode length
        if self.episode_start_time is not None and len(self.current_episode['timestamps']) > 0:
            self.current_episode['episode_length'] = (
                self.current_episode['timestamps'][-1] - self.episode_start_time
            )
        else:
            self.current_episode['episode_length'] = 0.0
        
        # Store episode data
        self.episode_data.append(self.current_episode.copy())
        
        # Calculate final position and orientation errors (like data_logger.py)
        final_position_error, final_orientation_error = self._calculate_final_errors()
        
        # Log success to txt file (matching data_logger.py format)
        self._log_success(final_position_error, final_orientation_error, self.current_episode['success'])
        
        # Print episode completion info
        failure_reason = " (MANUAL FAILURE)" if self.manual_failure else ""
        print(f"[DiffusionLogger] Episode {self.episode_id} completed{failure_reason} - "
              f"Success: {self.current_episode['success']}, "
              f"Pos error: {final_position_error:.4f}m, "
              f"Orient error: {final_orientation_error:.2f}°, "
              f"Steps: {self.current_episode['step']}, "
              f"Duration: {self.current_episode['episode_length']:.2f}s")
        
        # Save summary after each episode (in case of interruption)
        self.save_summary()
        
        # Reset for next episode
        self.episode_id += 1
        self.current_episode = {
            'step': 0,
            'object_poses': [],
            'target_poses': [],
            'ee_positions': [],
            'timestamps': [],
            'actions': [],
            'success': False,
            'episode_length': 0.0,
            'manual_failure': False
        }
        
        # Don't start next episode automatically - user will reset robot manually
        print(f"[DiffusionLogger] Episode {self.episode_id - 1} complete. Please reset robot and restart logger for next episode.")
        print(f"[DiffusionLogger] Use: python diffusion_policy_logger.py --log_dir {self.log_dir} --episode_id {self.episode_id}")
        self._episode_completed = True
    
    def _calculate_final_errors(self) -> tuple:
        """Calculate final position and orientation errors between object and target (matching data_logger.py)."""
        if not self.current_episode['object_poses'] or not self.current_episode['target_poses']:
            return float('inf'), float('inf')
        
        final_obj_pose = self.current_episode['object_poses'][-1]  # [x, y, z, qw, qx, qy, qz]
        final_target_pose = self.current_episode['target_poses'][-1]  # [x, y, z, qw, qx, qy, qz]
        
        # Position error calculation
        final_obj_pos = np.array(final_obj_pose[:3])  # x, y, z
        final_target_pos = np.array(final_target_pose[:3])  # x, y, z
        position_error = np.linalg.norm(final_obj_pos - final_target_pos)
        
        # Orientation error calculation (matching data_logger.py)
        obj_quat = np.array(final_obj_pose[3:7])  # [qw, qx, qy, qz]
        target_quat = np.array(final_target_pose[3:7])  # [qw, qx, qy, qz]
        
        # Normalize quaternions
        obj_quat = obj_quat / np.linalg.norm(obj_quat)
        target_quat = target_quat / np.linalg.norm(target_quat)
        
        if SCIPY_AVAILABLE:
            # Use scipy rotation (matching data_logger.py)
            r_obj = R.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]])
            r_target = R.from_quat([target_quat[1], target_quat[2], target_quat[3], target_quat[0]])
            
            # Compute relative rotation from target to actual (matching data_logger.py)
            r_rel = r_obj.inv() * r_target
            
            # Yaw only (matching data_logger.py)
            yaw_error = r_rel.as_euler('xyz', degrees=True)[2]
            diff = abs(yaw_error)
            
            # Handle wrap-around (matching data_logger.py)
            orientation_error = min(diff, 360 - diff)  # Always gets smallest angle
        else:
            # Fallback to simple quaternion distance
            dot_product = np.abs(np.dot(obj_quat, target_quat))
            orientation_error = 2 * np.arccos(np.clip(dot_product, 0, 1)) * 180 / np.pi
        
        return position_error, orientation_error
    
    def _log_success(self, position_error: float, orientation_error: float, is_success: bool):
        """Log success to txt file matching data_logger.py format."""
        # Use the success value determined by episode completion logic
        # is_success already accounts for manual failure, position AND orientation thresholds
        
        # Format failure reason
        failure_reason = ""
        if self.manual_failure:
            failure_reason = " (MANUAL_FAILURE)"
        elif position_error >= self.POSITION_THRESHOLD:
            failure_reason = f" (POS_ERROR>{self.POSITION_THRESHOLD*100:.1f}cm)"
        elif orientation_error >= self.ORIENTATION_THRESHOLD:
            failure_reason = f" (ORIENT_ERROR>{self.ORIENTATION_THRESHOLD:.1f}deg)"
        
        # Format initial yaw info
        yaw_info = ""
        if self.initial_yaw is not None:
            yaw_degrees = self.initial_yaw * 180 / 3.14159
            yaw_info = f", InitialYaw={self.initial_yaw:.3f}rad({yaw_degrees:.1f}deg)"
        
        with open(self.success_path, 'a') as f:
            f.write(f"Episode {self.episode_id}: Success={int(is_success)}{failure_reason}, "
                   f"PosError={position_error:.4f}m, OrientError={orientation_error:.2f}deg, "
                   f"Steps={self.current_episode['step']}, "
                   f"Duration={self.current_episode['episode_length']:.2f}s{yaw_info}\n")
    
    def get_success_rate(self) -> Tuple[float, int, int]:
        """Calculate current success rate."""
        if not self.episode_data:
            return 0.0, 0, 0
        
        total_episodes = len(self.episode_data)
        successful_episodes = sum(1 for ep in self.episode_data if ep['success'])
        success_rate = successful_episodes / total_episodes
        
        return success_rate, successful_episodes, total_episodes
    
    def save_summary(self):
        """Save summary statistics."""
        success_rate, successful, total = self.get_success_rate()
        
        summary_path = self.run_dir / f"summary_{self.timestamp}.txt"
        with open(summary_path, 'w') as f:
            f.write(f"Diffusion Policy Evaluation Summary\n")
            f.write(f"===================================\n")
            f.write(f"Total Episodes: {total}\n")
            f.write(f"Successful Episodes: {successful}\n")
            f.write(f"Success Rate: {success_rate:.2%}\n")
            if self.initial_yaw is not None:
                yaw_degrees = self.initial_yaw * 180 / 3.14159
                f.write(f"Initial Yaw: {self.initial_yaw:.3f} radians ({yaw_degrees:.1f} degrees)\n")
            f.write(f"Log Directory: {self.run_dir}\n")
            f.write(f"Timestamp: {datetime.datetime.now()}\n")
        
        print(f"[DiffusionLogger] Summary saved - Success Rate: {success_rate:.2%} ({successful}/{total})")
    
    def force_save_current_data(self):
        """Force save current episode data even if incomplete (emergency backup)."""
        if self.current_episode['step'] == 0:
            print("[INFO] No episode data to save.")
            return
        
        try:
            print(f"[INFO] Force saving {self.current_episode['step']} logged steps...")
            
            # Create a backup CSV with current data
            backup_csv_path = self.run_dir / f"incomplete_episode_{self.episode_id}_backup_{self.timestamp}.csv"
            
            # Write header and current data
            with open(backup_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                # Write header (same as _init_csv)
                header = [
                    'episode_id', 'step', 'timestamp',
                    'obj_x', 'obj_y', 'obj_z', 'obj_qw', 'obj_qx', 'obj_qy', 'obj_qz',
                    'raw_mocap_x', 'raw_mocap_y', 'raw_mocap_z', 'raw_mocap_qw', 'raw_mocap_qx', 'raw_mocap_qy', 'raw_mocap_qz',
                    'robot_x', 'robot_y', 'robot_z', 'robot_qw', 'robot_qx', 'robot_qy', 'robot_qz',
                    'target_x', 'target_y', 'target_z', 'target_qw', 'target_qx', 'target_qy', 'target_qz',
                    'ee_x', 'ee_y',
                    'action_x', 'action_y',
                    'initial_yaw',
                    'success'
                ]
                writer.writerow(header)
            
            # Copy existing CSV data to backup
            if self.csv_path.exists():
                with open(self.csv_path, 'r') as src, open(backup_csv_path, 'a', newline='') as dst:
                    # Skip header from source
                    lines = src.readlines()[1:]
                    dst.writelines(lines)
            
            # Write incomplete episode info
            incomplete_info_path = self.run_dir / f"incomplete_episode_{self.episode_id}_info_{self.timestamp}.txt"
            with open(incomplete_info_path, 'w') as f:
                f.write(f"Incomplete Episode {self.episode_id} Information\n")
                f.write(f"=======================================\n")
                f.write(f"Steps logged: {self.current_episode['step']}\n")
                f.write(f"Episode duration: {time.time() - (self.episode_start_time or time.time()):.2f}s\n")
                f.write(f"Reason: Early termination/error\n")
                f.write(f"Backup CSV: {backup_csv_path.name}\n")
                f.write(f"Timestamp: {datetime.datetime.now()}\n")
            
            print(f"[INFO] Backup saved to: {backup_csv_path}")
            print(f"[INFO] Episode info saved to: {incomplete_info_path}")
            
        except Exception as e:
            print(f"[ERROR] Force save failed: {e}")
            print("[WARNING] Some data may be lost.")
    
    def run_standalone_logging(self):
        """Run standalone logging loop that continuously monitors and logs real-world state."""
        if not ROS_AVAILABLE:
            print("[ERROR] ROS not available - cannot run standalone logging")
            return
        
        # Mark that we're in standalone mode to skip strict freshness checks
        self._in_standalone_mode = True
        
        print(f"[DiffusionLogger] Starting standalone logging loop...")
        print(f"[DiffusionLogger] Logging object and robot pose data every 100ms")
        
        loop_rate = 10.0  # Hz - log at 10Hz
        sleep_duration = 1.0 / loop_rate
        
        print(f"[DiffusionLogger] Using target pose: {self.target_pose[:3]} (position)")
        
        # Track consecutive missing data warnings to avoid spam
        missing_data_count = 0
        max_missing_warnings = 10
        
        while True:
            try:
                # Spin ROS to get latest data
                rclpy.spin_once(self, timeout_sec=0.01)
                
                # Check for manual failure
                if self.should_stop_episode():
                    # End episode immediately on manual failure
                    if self.manual_failure and self.current_episode['step'] > 0:
                        print("[INFO] Ending episode due to manual failure...")
                        self.end_episode(final_success=False)
                        break  # Exit after manual failure
                    continue
                
                # Check if we have valid mocap data
                if self.latest_raw_mocap is not None and self.latest_robot_pose is not None:
                    # Check data freshness in standalone mode (but be more lenient)
                    current_time = time.time()
                    mocap_age = current_time - (self.last_mocap_time or 0)
                    robot_age = current_time - (self.last_robot_pose_time or 0)
                    
                    # Only warn about stale object mocap data (robot pose warnings disabled)
                    if mocap_age > 10.0:  # 10s tolerance in standalone mode
                        print(f"[WARNING] Object mocap data is {mocap_age:.1f}s old")
                    # Skip robot pose age warnings - it's fine if it's old
                    
                    # Apply offset to get corrected object pose
                    object_pose = self.apply_mocap_offset(self.latest_raw_mocap)
                    
                    # Use robot pose as EE position (x, y only)
                    ee_position = self.latest_robot_pose[:2]
                    
                    # No action data in standalone mode - use zeros
                    action = [0.0, 0.0]
                    
                    # Log the step
                    episode_ended = self.log_step(
                        object_pose=object_pose,
                        target_pose=self.target_pose,
                        ee_position=ee_position,
                        action=action,
                        raw_mocap_pose=self.latest_raw_mocap,
                        robot_pose=self.latest_robot_pose
                    )
                    
                    if episode_ended:
                        print(f"[DiffusionLogger] Episode completed! Exiting so you can reset the robot.")
                        break  # Exit the logging loop
                    
                    # Reset missing data count since we have data
                    missing_data_count = 0
                
                else:
                    missing_data_count += 1
                    if missing_data_count <= max_missing_warnings:
                        print(f"[WARNING] No mocap data available yet... ({missing_data_count}/{max_missing_warnings})")
                    elif missing_data_count == max_missing_warnings + 1:
                        print("[WARNING] Suppressing further missing data warnings...")
                
                # Sleep to maintain loop rate
                time.sleep(sleep_duration)
                
            except Exception as e:
                print(f"[ERROR] Error in standalone logging loop: {e}")
                print("[INFO] Attempting to save current episode data before exiting...")
                if self.current_episode['step'] > 0:
                    try:
                        self.end_episode(final_success=False)
                        print("[INFO] Episode data saved successfully.")
                    except Exception as save_error:
                        print(f"[ERROR] Could not save episode data normally: {save_error}")
                        print("[INFO] Attempting emergency backup save...")
                        self.force_save_current_data()
                break
    
    def cleanup(self):
        """Clean up pygame and ROS resources."""
        if KEYBOARD_AVAILABLE:
            pygame.quit()
        if ROS_AVAILABLE:
            try:
                self.destroy_node()
                rclpy.shutdown()
            except Exception as e:
                # Ignore double shutdown errors
                pass


def main():
    parser = argparse.ArgumentParser(description='Diffusion Policy Logger for RMA comparison')
    parser.add_argument('--log_dir', type=str, required=True, 
                       help='Directory to save logs')
    parser.add_argument('--episode_id', type=int, default=1, 
                       help='Starting episode ID')
    parser.add_argument('--initial_yaw', '--initial-yaw', type=float, default=None,
                       help='Initial yaw angle in radians (e.g., 0.785 for 45 degrees)')
    parser.add_argument('--no-mocap', action='store_true',
                       help='Disable mocap data requirement (for testing without ROS)')
    parser.add_argument('--target_pose', type=float, nargs=7, 
                       default=[0.3, -0.2, 0.04, 1.0, 0.0, 0.0, 0.0],
                       help='Target pose [x y z qw qx qy qz] (default: 0.3 -0.2 0.04 1.0 0.0 0.0 0.0)')
    
    args = parser.parse_args()
    
    # Initialize ROS if available
    if ROS_AVAILABLE:
        rclpy.init(args=None)
    
    # Create logger
    logger = DiffusionPolicyLogger(args.log_dir, args.episode_id, args.initial_yaw, 
                                   require_mocap_data=not args.no_mocap, target_pose=args.target_pose)
    
    print("Diffusion Policy Logger initialized.")
    print("Running in single-episode mode - logging one episode then exiting.")
    print("Reset your robot manually between episodes and restart the logger.")
    print("Press 'f' key during execution to manually mark episode as failed.")
    print("Press Ctrl+C to stop logging early.")
    
    # Run standalone logging loop
    try:
        logger.run_standalone_logging()
    except KeyboardInterrupt:
        print("\n[INFO] Stopping logger...")
        # Force end current episode if it's still running
        if logger.current_episode['step'] > 0:
            print("[INFO] Ending current episode due to early shutdown...")
            logger.end_episode(final_success=False)
        else:
            print("[INFO] No data to save - episode hadn't started yet.")
    except Exception as e:
        print(f"\n[ERROR] Logger crashed: {e}")
        # Force end current episode if it's still running
        if logger.current_episode['step'] > 0:
            print("[INFO] Saving data from incomplete episode...")
            try:
                logger.end_episode(final_success=False)
            except Exception as save_error:
                print(f"[ERROR] Normal save failed: {save_error}")
                print("[INFO] Using emergency backup save...")
                logger.force_save_current_data()
        else:
            print("[INFO] No data to save - episode hadn't started yet.")
    finally:
        # Always save summary and cleanup, even if episode was incomplete
        try:
            logger.save_summary()
            print("[INFO] Final summary saved.")
        except Exception as e:
            print(f"[WARNING] Could not save summary: {e}")
        
        try:
            logger.cleanup()
        except Exception as e:
            print(f"[WARNING] Cleanup error: {e}")
        
        print("[INFO] Logger shutdown complete.")
    
    # Example usage (remove in actual deployment):
    """
    # Example integration with diffusion policy:
    
    for episode in range(num_episodes):
        # Reset environment, get initial observations
        object_pose = env.get_object_pose()  # [x, y, z, qw, qx, qy, qz]
        target_pose = env.get_target_pose()  # [x, y, z, qw, qx, qy, qz]
        
        # Episode will automatically start (logger.start_episode() called in constructor/end_episode)
        
        while True:  # Episode runs until completion (detected automatically)
            # Check for manual failure (user pressed 'f' key)
            if logger.should_stop_episode():
                print("Episode stopped due to manual failure!")
                break
            
            # Get action from diffusion policy
            action = diffusion_policy.predict(observation)  # [x, y]
            
            # Execute action
            ee_position = env.get_ee_position()  # [x, y]
            
            # Log step - returns True if episode ended automatically
            # Episodes end when: object stationary for 2s, max steps reached, or manual failure
            episode_ended = logger.log_step(
                object_pose=object_pose,
                target_pose=target_pose, 
                ee_position=ee_position,
                action=action,
                # success=success  # No longer needed - calculated automatically
                # raw_mocap_pose=raw_mocap,  # Optional, uses ROS subscription if None
                # robot_pose=robot_pose      # Optional, uses ROS subscription if None
            )
            
            if episode_ended:
                break  # Episode completed automatically
            
            # Update for next step
            object_pose = env.get_object_pose()
            target_pose = env.get_target_pose()
        
        # Episode already ended automatically - no need to call logger.end_episode()
    
    # Save final summary and cleanup
    logger.save_summary()
    logger.cleanup()  # Clean up pygame and ROS resources
    
    # Shutdown ROS if available
    if ROS_AVAILABLE:
        rclpy.shutdown()
    
    # Manual failure usage:
    # - Run the diffusion policy loop
    # - If you see the policy failing, press 'f' key
    # - The episode will be marked as failed and stopped  
    # - Summary will be automatically saved with failure statistics
    # - Make sure to call logger.cleanup() when done
    """


if __name__ == "__main__":
    main()