import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import LineCollection
import os
import argparse
from scipy.spatial.transform import Rotation

# File path - update this to your CSV file
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-163701.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250817-213225.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250817-213225.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/08-17/episode_20250817-213225_fixed.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250818-120108.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250818-121014.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250818-135525.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-130716.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-131710.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-131907.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-132105.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-130425.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-134624.csv'


# With rma
# bottom com
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-162936.csv'

# # middle com
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-163144.csv'

# # top com
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-163340.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-165344.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-173705.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-174353.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250819-174717.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/08-19/rma/episode_20250819-174717.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250820-141824.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250820-145650.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-120923.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-170346.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-171023.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-171738.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-172028.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-173049.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-173701.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250821-171547.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-121509.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-121934.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-122111.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-122954.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-123301.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-123858.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-124316.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-124730.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-170635.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250822-204532.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250823-172600.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250824-212235.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250825-215843.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250825-220638.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250825-221039.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250825-221219.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250825-221420.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250826-142326.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250826-143453.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250826-143617.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250826-203017.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250826-203420.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250826-203630.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250827-170055.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250827-170701.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250827-170928.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250827-171344.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250829-185329.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250829-191217.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250829-193801.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-150713.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-151512.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-152455.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-153913.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-154157.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-231039.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-231749.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250830-234351.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250901-141936.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250901-142541.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250901-144152.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250901-234357.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250902-002948.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250902-002332.csv'\

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250902-001401.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250901-213540.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250901-213829.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250903-234344.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250903-235514.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250908-225242.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250908-231647.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250908-222856.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-004337.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-005431.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250902-002332.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-011817.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-012917.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-013512.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-013959.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-014510.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-015536.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-015947.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-020536.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-021437.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-022343.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-09/night_run/episode_20250909-023127.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-125801.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-131314.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-131051.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-131850.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-131850.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-152120.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-155349.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250909-231933.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250910-124902.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250910-125445.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250910-141902.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250910-143639.csv'

# Parse command line arguments
parser = argparse.ArgumentParser(description='Generate T-block manipulation animation from CSV data')
parser.add_argument('--csv_path', type=str, 
                   default='/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250902-012213.csv',
                   help='Path to input CSV file')
parser.add_argument('--output_path', type=str, default=None,
                   help='Path for output animation file (optional)')
parser.add_argument('--auto_mode', action='store_true',
                   help='Run in automatic mode (no display, just save)')

args = parser.parse_args()
file_path = args.csv_path

# Read the CSV
df = pd.read_csv(file_path)

# Check if ensemble statistics are available
has_ensemble_stats = 'theta_ens' in df.columns and 'sigma_ens' in df.columns
has_vlm_stats = 'theta_vlm' in df.columns and 'sigma_vlm' in df.columns

print(f"Ensemble stats available: {has_ensemble_stats}")
print(f"VLM stats available: {has_vlm_stats}")
if has_ensemble_stats:
    print(f"Ensemble mean range: {df['theta_ens'].min():.4f} to {df['theta_ens'].max():.4f}")
    print(f"Ensemble sigma range: {df['sigma_ens'].min():.6f} to {df['sigma_ens'].max():.6f}")
if has_vlm_stats:
    print(f"VLM theta: {df['theta_vlm'].iloc[0]:.4f}, VLM sigma: {df['sigma_vlm'].iloc[0]:.6f}")

# Extract log name from file path
log_name = os.path.basename(file_path).replace('.csv', '')
# Extract just the date and time part (assuming format: episode_YYYYMMDD-HHMMSS)
if 'episode_' in log_name:
    date_time_str = log_name.replace('episode_', '')
    # Parse the date and time for better formatting
    try:
        date_part = date_time_str[:8]  # YYYYMMDD
        time_part = date_time_str[9:15]  # HHMMSS
        formatted_log_name = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
    except:
        formatted_log_name = date_time_str
else:
    formatted_log_name = log_name

# Optional: Filter to specific time range
# df = df[df["episode_time"] <= 55]

def quaternion_to_yaw(qw, qx, qy, qz):
    """Convert quaternion to yaw angle (rotation around z-axis)"""
    return 2 * np.arctan2(qz, qw)

def draw_t_block(ax, x, y, rotation=0, color='blue', alpha=0.7, linewidth=2, fill=True):
    """Draw T-block using the exact polygon from reference code"""
    t_coords = np.array([
        [-1.2, 0.6], [1.2, 0.6], [1.2, 0.1], [0.3, 0.1],
        [0.3, -1.5], [-0.3, -1.5], [-0.3, 0.1], [-1.2, 0.1], [-1.2, 0.6]
    ])
    center_offset = (t_coords.min(axis=0) + t_coords.max(axis=0)) / 2
    t_coords = (t_coords - center_offset)

    # Scale to fit 0.2m width and height
    scale_x = 0.2 / (t_coords[:, 0].max() - t_coords[:, 0].min())
    scale_y = 0.2 / (t_coords[:, 1].max() - t_coords[:, 1].min())
    t_coords = t_coords * [scale_x, scale_y]

    # Apply rotation
    rot = np.array([[np.cos(rotation), -np.sin(rotation)],
                    [np.sin(rotation),  np.cos(rotation)]])
    coords = np.dot(t_coords, rot.T)

    # Translate to position
    coords[:, 0] += x
    coords[:, 1] += y

    # Remove old T-block if exists
    if hasattr(ax, 'current_tblock'):
        ax.current_tblock.remove()
    
    # Draw polygon
    t_block = Polygon(coords, facecolor=color if fill else 'none',
                      edgecolor=color, alpha=alpha, linewidth=linewidth)
    ax.add_patch(t_block)
    ax.current_tblock = t_block
    
    return t_block

def plot_colored_line(ax, x, y, time, cmap_name='viridis', linewidth=2.5):
    """Plots a colored line where color corresponds to time."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(time.min(), time.max())
    lc = LineCollection(segments, cmap=cmap_name, norm=norm, linewidth=linewidth)
    lc.set_array(time)
    return ax.add_collection(lc), norm

# Set up the figure based on available data
if has_ensemble_stats:
    # Create 3 subplots: animation, z_1, and ensemble stats
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 6))
    ensemble_ax = ax3
else:
    # Original 2 subplot layout
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ensemble_ax = None

# Main animation axis
ax1.set_aspect('equal')
ax1.set_xlabel('y position (m)', fontsize=12)
ax1.set_ylabel('x position (m)', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.set_xlim([-0.45, 0.45])
ax1.set_ylim([0.0, 0.65])

# Z-value plot (right side)
ax2.set_xlabel('Episode Time (s)')
ax2.set_ylabel('z_1 value')
ax2.set_title('Latent Variable z_1 Over Time')
ax2.grid(True, alpha=0.3)

# Plot the full z_1 trajectory in gray background
ax2.plot(df['episode_time'], df['z_1'], 'gray', alpha=0.3, linewidth=1)
z_highlight, = ax2.plot([], [], 'b-', linewidth=2)
z_current, = ax2.plot([], [], 'bo', markersize=8)

# Compute y-axis range for both COM plots to use the same range
if has_ensemble_stats:
    z1_min, z1_max = df['z_1'].min(), df['z_1'].max()
    ens_min, ens_max = df['theta_ens'].min(), df['theta_ens'].max()
    com_min = min(z1_min, ens_min)
    com_max = max(z1_max, ens_max)
    # Add some padding
    com_range = com_max - com_min
    com_padding = com_range * 0.45
    com_ylim = (com_min - com_padding, com_max + com_padding)
    ax2.set_ylim(com_ylim)

# Set up ensemble plot if available
if has_ensemble_stats:
    ensemble_ax.set_xlabel('Episode Time (s)')
    ensemble_ax.set_ylabel('COM Estimates')
    ensemble_ax.set_title('Ensemble Statistics vs VLM Prior')
    ensemble_ax.grid(True, alpha=0.3)
    
    # Plot ensemble mean and sigma as error bars
    ensemble_ax.plot(df['episode_time'], df['theta_ens'], 'g-', alpha=0.3, linewidth=1, label='Ensemble Mean')
    theta_ens_highlight, = ensemble_ax.plot([], [], 'g-', linewidth=2, label='Ensemble Mean (current)')
    
    # Plot ensemble uncertainty as shaded region
    ensemble_ax.fill_between(df['episode_time'], 
                           df['theta_ens'] - df['sigma_ens'],
                           df['theta_ens'] + df['sigma_ens'], 
                           alpha=0.2, color='green', label='Ensemble ±1σ')
    
    # Plot VLM prior as horizontal lines if available
    if has_vlm_stats and df['theta_vlm'].nunique() > 1:  # VLM values change over time
        ensemble_ax.plot(df['episode_time'], df['theta_vlm'], 'r--', alpha=0.3, linewidth=1, label='VLM Prior')
        vlm_highlight, = ensemble_ax.plot([], [], 'r--', linewidth=2, label='VLM Prior (current)')
    elif has_vlm_stats:  # Constant VLM values
        vlm_theta = df['theta_vlm'].iloc[0]
        vlm_sigma = df['sigma_vlm'].iloc[0] 
        ensemble_ax.axhline(y=vlm_theta, color='red', linestyle='--', alpha=0.7, 
                           label=f'VLM θ={vlm_theta:.3f}')
        ensemble_ax.axhspan(vlm_theta - vlm_sigma, vlm_theta + vlm_sigma, 
                           alpha=0.1, color='red', label=f'VLM ±σ={vlm_sigma:.3f}')
    
    ensemble_ax.legend(loc='upper right')
    
    # Set the same y-axis range for ensemble plot
    ensemble_ax.set_ylim(com_ylim)
    
    # Initialize ensemble plot elements
    if has_vlm_stats and df['theta_vlm'].nunique() > 1:
        ensemble_elements = [theta_ens_highlight, vlm_highlight]
    else:
        ensemble_elements = [theta_ens_highlight]
else:
    ensemble_elements = []

# Initialize plot elements
ee_point, = ax1.plot([], [], 'o', color='blue', markersize=10, zorder=5)
target_point, = ax1.plot([], [], marker='*', color='gold', markersize=15, 
                        markeredgecolor='black', markeredgewidth=1.1, zorder=4)

# Initialize trail elements
ee_trail_x = []
ee_trail_y = []
obj_trail_x = []
obj_trail_y = []
max_trail_length = 100

# Line collections for trails will be created dynamically
ee_line_collection = None
obj_line_collection = None

# Time text
time_text = ax1.text(0.05, 0.05, '', transform=ax1.transAxes, fontsize=12,
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

def compute_ee_path_length():
    """Compute path length from current trail"""
    if len(ee_trail_x) > 1:
        dx = np.diff(ee_trail_x)
        dy = np.diff(ee_trail_y)
        return np.sum(np.sqrt(dx**2 + dy**2))
    return 0.0

# Draw initial T-block position as outline
first_row = df.iloc[0]
initial_rotation = quaternion_to_yaw(first_row['obj_qw'], first_row['obj_qx'], 
                                    first_row['obj_qy'], first_row['obj_qz'])

initial_tblock = draw_t_block(ax1, -first_row['obj_y'], first_row['obj_x'], 
                              rotation=initial_rotation, color='#1f77b4', 
                              alpha=1.0, linewidth=2, fill=False)

# Initial end-effector position marker
ax1.plot(-first_row['ee_y'], first_row['ee_x'], 'o', color='lightblue', 
         markersize=8, alpha=0.8, markerfacecolor='none', markeredgewidth=2, zorder=3)

# Target star (if target is in data)
if 'target_x' in df.columns:
    ax1.plot(-first_row['target_y'], first_row['target_x'], marker='*', 
            color='gold', markersize=15, markeredgecolor='black', 
            markeredgewidth=1.1, alpha=0.7, zorder=3)

# Time markers tracking
time_markers_added = set()

def init():
    """Initialize animation"""
    ee_trail_x.clear()
    ee_trail_y.clear()
    obj_trail_x.clear()
    obj_trail_y.clear()
    time_markers_added.clear()
    return []

def update(frame):
    """Update animation for each frame"""
    global ee_line_collection, obj_line_collection
    
    row = df.iloc[frame]
    
    # Draw T-block at current position
    rotation = quaternion_to_yaw(row['obj_qw'], row['obj_qx'], row['obj_qy'], row['obj_qz'])
    draw_t_block(ax1, -row['obj_y'], row['obj_x'], rotation=rotation, 
                color='#1f77b4', alpha=0.8, linewidth=2, fill=True)
    
    # Update end-effector
    ee_point.set_data([-row['ee_y']], [row['ee_x']])
    
    # Update target
    if 'target_x' in df.columns:
        target_point.set_data([-row['target_y']], [row['target_x']])
    
    # Update trails
    ee_trail_x.append(-row['ee_y'])
    ee_trail_y.append(row['ee_x'])
    obj_trail_x.append(-row['obj_y'])
    obj_trail_y.append(row['obj_x'])
    
    # Keep only recent trail points
    if len(ee_trail_x) > max_trail_length:
        ee_trail_x.pop(0)
        ee_trail_y.pop(0)
    if len(obj_trail_x) > max_trail_length:
        obj_trail_x.pop(0)
        obj_trail_y.pop(0)
    
    # Update trail lines using LineCollection (colored by time)
    if len(ee_trail_x) > 1:
        if ee_line_collection is not None:
            ee_line_collection.remove()
        
        trail_time = df['episode_time'].iloc[max(0, frame - len(ee_trail_x) + 1):frame + 1]
        ee_line_collection, _ = plot_colored_line(ax1, np.array(ee_trail_x), 
                                                  np.array(ee_trail_y), 
                                                  trail_time, cmap_name='Blues', 
                                                  linewidth=2.5)
    
    if len(obj_trail_x) > 1:
        if obj_line_collection is not None:
            obj_line_collection.remove()
        
        trail_time = df['episode_time'].iloc[max(0, frame - len(obj_trail_x) + 1):frame + 1]
        obj_line_collection, _ = plot_colored_line(ax1, np.array(obj_trail_x), 
                                                   np.array(obj_trail_y), 
                                                   trail_time, cmap_name='Oranges', 
                                                   linewidth=2.5)
    
    # Add time markers every 5 seconds
    time_sec = int(np.round(row['episode_time']))
    if time_sec % 5 == 0 and time_sec not in time_markers_added:
        ax1.scatter(-row['ee_y'], row['ee_x'], facecolors='blue', 
                   edgecolors='black', s=42, linewidth=0.5, 
                   marker='o', alpha=1.0, zorder=4)
        ax1.text(-row['ee_y'], row['ee_x'] + 0.015, f"{time_sec}s",
                fontsize=8, ha='center', va='bottom', color='black')
        
        ax1.scatter(-row['obj_y'], row['obj_x'], facecolors='none', 
                   edgecolors='saddlebrown', s=40, linewidth=0.7, 
                   marker='o', zorder=4)
        ax1.text(-row['obj_y'], row['obj_x'] - 0.015, f"{time_sec}s",
                fontsize=8, ha='center', va='top', color='saddlebrown')
        
        time_markers_added.add(time_sec)
    
    # Update z_1 plot
    if frame > 0:
        z_highlight.set_data(df['episode_time'].iloc[:frame+1], df['z_1'].iloc[:frame+1])
    z_current.set_data([row['episode_time']], [row['z_1']])
    
    # Update ensemble plots if available
    if has_ensemble_stats and frame > 0:
        theta_ens_highlight.set_data(df['episode_time'].iloc[:frame+1], df['theta_ens'].iloc[:frame+1])
        if has_vlm_stats and df['theta_vlm'].nunique() > 1:
            vlm_highlight.set_data(df['episode_time'].iloc[:frame+1], df['theta_vlm'].iloc[:frame+1])
    
    # Update time text with ensemble stats
    path_length = compute_ee_path_length()
    base_text = f'Time: {row["episode_time"]:.2f}s\nz_1: {row["z_1"]:.4f}\nPath: {path_length:.3f}m'
    
    if has_ensemble_stats:
        ens_mean = row["theta_ens"]
        ens_sigma = row["sigma_ens"] 
        ensemble_text = f'\nEns μ: {ens_mean:.4f}\nEns σ: {ens_sigma:.6f}'
        base_text += ensemble_text
    
    if has_vlm_stats:
        vlm_theta = row["theta_vlm"]
        vlm_sigma = row["sigma_vlm"]
        vlm_text = f'\nVLM θ: {vlm_theta:.4f}\nVLM σ: {vlm_sigma:.6f}'
        base_text += vlm_text
        
    time_text.set_text(base_text)
    
    return [ee_point, target_point, time_text, z_highlight, z_current] + ensemble_elements

# Calculate interval for real-time playback
if len(df) > 1:
    avg_time_diff = (df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]) / (len(df) - 1)
    interval = avg_time_diff * 1000  # Convert to milliseconds
else:
    interval = 50  # Default 50ms

# IMPORTANT: Set playback_speed to 1.0 for real-time
playback_speed = 1.0  # Keep this at 1.0 for real-time!
interval = interval / playback_speed

print(f"Creating 2D animation with {len(df)} frames...")
print(f"Total duration: {df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]:.2f} seconds")
print(f"Interval between frames: {interval:.2f} ms")
print(f"Playback speed: {playback_speed}x")

# Print debug info
print(f"Object X range: {df['obj_x'].min():.3f} to {df['obj_x'].max():.3f}")
print(f"Object Y range: {df['obj_y'].min():.3f} to {df['obj_y'].max():.3f}")
print(f"EE X range: {df['ee_x'].min():.3f} to {df['ee_x'].max():.3f}")
print(f"EE Y range: {df['ee_y'].min():.3f} to {df['ee_y'].max():.3f}")

# Create animation
anim = FuncAnimation(fig, update, frames=len(df), init_func=init,
                    interval=interval, blit=False, repeat=True)

# Calculate the correct FPS for real-time video
# FPS = number of frames / total time duration
total_duration_seconds = df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]
if total_duration_seconds > 0:
    real_time_fps = len(df) / total_duration_seconds
else:
    real_time_fps = 30  # Default fallback

print(f"Using FPS for real-time playback: {real_time_fps:.2f}")

# Save animation as video
if args.output_path:
    output_filename = args.output_path
else:
    filename_base = os.path.splitext(os.path.basename(file_path))[0]
    output_filename = f"{filename_base}_2d_animation_realtime.mp4"

# Save as MP4 with correct FPS for real-time playback
try:
    # Use the calculated real-time FPS instead of fixed 30
    writer = FFMpegWriter(fps=real_time_fps, metadata=dict(artist='Me'), bitrate=1800)
    anim.save(output_filename, writer=writer)
    print(f"Animation saved as {output_filename} (real-time version)")
    print(f"Video duration will be: {total_duration_seconds:.2f} seconds")
except Exception as e:
    print(f"Could not save as MP4: {e}")
    print("Make sure ffmpeg is installed: sudo apt-get install ffmpeg")
    
    # Try saving as GIF as fallback
    try:
        output_filename_gif = f"{filename_base}_2d_animation.gif"
        # For GIF, we need to adjust the FPS to be reasonable (GIFs don't handle high FPS well)
        gif_fps = min(10, real_time_fps)
        anim.save(output_filename_gif, writer='pillow', fps=gif_fps)
        print(f"Animation saved as {output_filename_gif} instead (at {gif_fps:.1f} fps)")
    except Exception as e2:
        print(f"Could not save as GIF either: {e2}")

# Adjust layout to prevent overlap
plt.tight_layout()

# Show the animation in the window (unless in auto mode)
if not args.auto_mode:
    plt.show()