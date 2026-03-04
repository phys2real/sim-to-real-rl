from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner
import yaml
import torch
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
from rl_games.algos_torch.encoders_cfg import USE_HAMMER


def load_agent(checkpoint_path):
    """
    Load a trained policy from an RL-Games checkpoint.

    Args:
        checkpoint_path (str): Path to the saved policy checkpoint.

    Returns:
        BasePlayer: Loaded policy ready for inference.
    """
    # Load the RL-Games configuration and checkpoint
    config_path = "/home/maggiewang/Workspace/sim-to-real-rl/rl_games_ppo_cfg_hammer.yaml" if USE_HAMMER \
         else "/home/maggiewang/Workspace/sim-to-real-rl/rl_games_ppo_cfg_rma.yaml"

    # Parse the YAML configuration file
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Update configuration for inference
    config["params"]["load_checkpoint"] = True
    config["params"]["load_path"] = checkpoint_path
    config["params"]["config"]["env_name"] = "RealWorldEnv-v0"

    # Initialize the runner
    runner = Runner()
    runner.load(config)  # Pass the parsed dictionary

    # Load the trained policy
    agent: BasePlayer = runner.create_player()
    agent.restore(checkpoint_path)

    print(f"Loaded agent from: {checkpoint_path}")
    return agent


def load_feature_extractor(checkpoint_path):
    """
    Loads a feature extractor from a checkpoint.

    Args:
        checkpoint_path (str): Path to the saved feature extractor checkpoint.
    """
    cnn = feature_extractor.FeatureExtractorNetwork()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn.to(device)

    print(f"Loading feature extractor checkpoint from {checkpoint_path}")
    cnn.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    cnn.eval()

    return cnn

def action_to_joint_positions(actions, joint_limits, scale=0.7, 
                              offset=[0.0, 0.2, 0.3, 0.0, 0.5, 0.0]):
    """
    Use
    joint_positions = self._raw_actions * self._scale + self._offset
    Args:
        actions (numpy.ndarray): Actions from policy.
        joint_limits (dict): Dictionary of joint limits.
    Returns:
        numpy.ndarray: Real joint positions.
    """
    joint_positions = []

    if isinstance(actions, torch.Tensor):
        actions = actions.cpu().numpy()

    for i, joint_name in enumerate(joint_limits):
        if joint_name == "open_gripper":
            # Closed gripper positions
            joint_positions.append(0.0)
            joint_positions.append(-0.0284956)
            joint_positions.append(0.0284956)
            continue

        min_limit, max_limit = joint_limits[joint_name]
        joint_pos = actions[i] * scale + offset[i]
        joint_pos = np.clip(joint_pos, min_limit, max_limit)
        joint_positions.append(joint_pos)

    return np.array(joint_positions)

def preprocess_images(image):
    """
    Preprocesses an image for the feature extractor.
    Args:
        image (numpy.ndarray): Image to preprocess.
    Returns:
        torch.Tensor: Preprocessed image.
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = torch.tensor(image / 255.0, dtype=torch.float32)
    # Unsqueeze to add batch dimension
    image = image.unsqueeze(0)
    image = image.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return image



class EMAFilter:
    def __init__(self, alpha=0.7):  # Smoothing factor
        self.alpha = alpha
        self.filtered_tvec = None
        self.filtered_quat = None  # Store rotation as a quaternion
        self.filtered_rvec = None

    def update_tvec(self, tvec):
        """Smooth translation vector (tvec)"""
        if self.filtered_tvec is None:
            self.filtered_tvec = tvec
        else:
            self.filtered_tvec = self.alpha * tvec + (1 - self.alpha) * self.filtered_tvec
        return self.filtered_tvec

    def update_rvec(self, rvec):
        """Smooth rotation vector (rvec) by converting it to a quaternion"""
        R_mat, _ = cv2.Rodrigues(rvec)  # Convert to rotation matrix
        quaternion = R.from_matrix(R_mat).as_quat()

        if self.filtered_quat is None:
            self.filtered_quat = quaternion
        else:
            self.filtered_quat = self.alpha * quaternion + (1 - self.alpha) * self.filtered_quat
            self.filtered_quat /= np.linalg.norm(self.filtered_quat)  # Normalize quaternion

        smoothed_R_mat = R.from_quat(self.filtered_quat).as_matrix()
        smoothed_rvec, _ = cv2.Rodrigues(smoothed_R_mat)
        self.filtered_rvec = smoothed_rvec
        return self.filtered_rvec
    
    def filtered_pose(self):
        return self.filtered_tvec, self.filtered_rvec

def inversePerspective(rvec, tvec):
    R_mat, _ = cv2.Rodrigues(rvec)
    R_mat = R_mat.T
    inv_tvec = -np.dot(R_mat, tvec)
    inv_rvec, _ = cv2.Rodrigues(R_mat)
    return inv_rvec, inv_tvec

def relativePosition(rvec1, tvec1, rvec2, tvec2):
    rvec1, tvec1 = rvec1.reshape((3, 1)), tvec1.reshape((3, 1))
    rvec2, tvec2 = rvec2.reshape((3, 1)), tvec2.reshape((3, 1))

    inv_rvec, inv_tvec = inversePerspective(rvec2, tvec2)
    info = cv2.composeRT(rvec1, tvec1, inv_rvec, inv_tvec)
    composed_rvec, composed_tvec = info[0], info[1]

    return composed_rvec, composed_tvec

kalman_filters = {}

def initialize_kalman():
    """Initialize and return a new Kalman filter for z-axis (depth)."""
    kalman = cv2.KalmanFilter(2, 1)  # 2 state variables (z, z_velocity) and 1 measurement (z)
    kalman.measurementMatrix = np.array([[1, 0]], np.float32)
    kalman.transitionMatrix = np.array([[1, 1], [0, 1]], np.float32)  # Including velocity
    kalman.processNoiseCov = np.array([[1e-4, 0], [0, 1e-3]], np.float32)  # Process noise
    kalman.measurementNoiseCov = np.array([[0.1]], np.float32)  # Measurement noise
    kalman.errorCovPost = np.array([[0.5, 0], [0, 0.5]], np.float32)
    kalman.statePost = np.array([[0.72], [0]], np.float32)  # Initial z and z_velocity
    return kalman

def kalman_filter_z(tvec, marker_id):
    """Apply Kalman filter to the z-axis of the tvec for a specific marker."""
    if marker_id not in kalman_filters:
        kalman_filters[marker_id] = initialize_kalman()

    kalman = kalman_filters[marker_id]
    measured_z = np.array([[np.float32(tvec[2])]])
    kalman.correct(measured_z)  # Update with measurement
    predicted = kalman.predict()  # Predict the next state
    tvec[2] = predicted[0, 0]  # Update the z value with prediction
    return tvec