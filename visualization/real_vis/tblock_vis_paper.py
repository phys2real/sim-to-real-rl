#!/usr/bin/env python3
"""
Static T-block manipulation visualization for paper publication.
Creates a multi-panel figure showing key phases of manipulation with publication-ready formatting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
import os
import argparse
from scipy.spatial.transform import Rotation

# Set font to PT Sans for consistency with other figures
import matplotlib.font_manager as fm
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS55F.ttf')  # Regular
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS75F.ttf')  # Bold
plt.rcParams['font.family'] = 'PT Sans'

def quaternion_to_yaw(qw, qx, qy, qz):
    """Convert quaternion to yaw angle (rotation around z-axis)"""
    return 2 * np.arctan2(qz, qw)

def draw_t_block(ax, x, y, rotation=0, color='blue', alpha=0.7, linewidth=2, fill=True, label=None):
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

    # Draw polygon
    t_block = Polygon(coords, facecolor=color if fill else 'none',
                      edgecolor=color, alpha=alpha, linewidth=linewidth, label=label)
    ax.add_patch(t_block)
    
    return t_block

def plot_colored_trajectory(ax, x, y, time, cmap_name='viridis', linewidth=3):
    """Plots a colored trajectory where color corresponds to time."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(time.min(), time.max())
    lc = LineCollection(segments, cmap=cmap_name, norm=norm, linewidth=linewidth)
    lc.set_array(time)
    return ax.add_collection(lc), norm

def create_paper_visualization(csv_path, output_path=None):
    """Create publication-ready static visualization"""
    
    # Read the CSV
    df = pd.read_csv(csv_path)
    
    # Extract log name for title
    log_name = os.path.basename(csv_path).replace('.csv', '')
    if 'episode_' in log_name:
        date_time_str = log_name.replace('episode_', '')
        try:
            date_part = date_time_str[:8]  # YYYYMMDD
            time_part = date_time_str[9:15]  # HHMMSS
            formatted_log_name = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {time_part[:2]}:{time_part[2:4]}"
        except:
            formatted_log_name = date_time_str
    else:
        formatted_log_name = log_name
    
    # Check if ensemble statistics are available
    has_ensemble_stats = 'theta_ens' in df.columns and 'sigma_ens' in df.columns
    has_vlm_stats = 'theta_vlm' in df.columns and 'sigma_vlm' in df.columns
    
    # Create figure with 3 panels
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Panel 1: Manipulation trajectory overview
    ax1.set_aspect('equal')
    ax1.set_xlabel('Y Position (m)', fontsize=18, fontweight='bold')
    ax1.set_ylabel('X Position (m)', fontsize=18, fontweight='bold')
    ax1.set_title('T-Block Manipulation Trajectory', fontsize=20, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linewidth=1)
    ax1.set_xlim([-0.45, 0.45])
    ax1.set_ylim([0.0, 0.65])
    ax1.tick_params(axis='both', which='major', labelsize=14, width=2, length=6)
    
    # Plot full trajectories
    ee_trajectory, norm_ee = plot_colored_trajectory(ax1, -df['ee_y'], df['ee_x'], 
                                                    df['episode_time'], cmap_name='Blues', linewidth=3)
    obj_trajectory, norm_obj = plot_colored_trajectory(ax1, -df['obj_y'], df['obj_x'], 
                                                      df['episode_time'], cmap_name='Oranges', linewidth=3)
    
    # Add start and end positions
    first_row = df.iloc[0]
    last_row = df.iloc[-1]
    
    # Initial positions (lighter colors)
    initial_rotation = quaternion_to_yaw(first_row['obj_qw'], first_row['obj_qx'], 
                                        first_row['obj_qy'], first_row['obj_qz'])
    draw_t_block(ax1, -first_row['obj_y'], first_row['obj_x'], rotation=initial_rotation, 
                color='lightblue', alpha=0.5, linewidth=2, fill=False, label='Initial Position')
    
    ax1.plot(-first_row['ee_y'], first_row['ee_x'], 'o', color='lightblue', 
             markersize=12, alpha=0.8, markerfacecolor='lightblue', 
             markeredgecolor='darkblue', markeredgewidth=2, label='Start EE')
    
    # Final positions (darker colors)
    final_rotation = quaternion_to_yaw(last_row['obj_qw'], last_row['obj_qx'], 
                                      last_row['obj_qy'], last_row['obj_qz'])
    draw_t_block(ax1, -last_row['obj_y'], last_row['obj_x'], rotation=final_rotation,
                color='darkblue', alpha=0.8, linewidth=3, fill=True, label='Final Position')
    
    ax1.plot(-last_row['ee_y'], last_row['ee_x'], 'o', color='darkblue', 
             markersize=12, markerfacecolor='darkblue', markeredgecolor='black', 
             markeredgewidth=2, label='End EE')
    
    # Target position if available
    if 'target_x' in df.columns:
        ax1.plot(-first_row['target_y'], first_row['target_x'], marker='*', 
                color='gold', markersize=18, markeredgecolor='black', 
                markeredgewidth=2, label='Target', zorder=5)
    
    # Add time markers every 10 seconds
    for time_sec in range(0, int(df['episode_time'].max()) + 1, 10):
        if time_sec == 0:
            continue
        closest_idx = df.iloc[(df['episode_time'] - time_sec).abs().argsort()[:1]].index[0]
        row = df.iloc[closest_idx]
        
        ax1.scatter(-row['ee_y'], row['ee_x'], facecolors='blue', 
                   edgecolors='white', s=80, linewidth=2, 
                   marker='o', alpha=1.0, zorder=4)
        ax1.text(-row['ee_y'], row['ee_x'] + 0.025, f"{time_sec}s",
                fontsize=12, ha='center', va='bottom', color='darkblue', 
                fontweight='bold')
    
    # Legend for trajectory panel
    legend = ax1.legend(loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True)
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(1)
    
    # Panel 2: Latent variable z_1 over time
    ax2.set_xlabel('Episode Time (s)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('Latent Variable z1', fontsize=18, fontweight='bold')
    ax2.set_title('Adaptation Signal Evolution', fontsize=20, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linewidth=1)
    ax2.tick_params(axis='both', which='major', labelsize=14, width=2, length=6)
    
    ax2.plot(df['episode_time'], df['z_1'], 'b-', linewidth=4, alpha=0.8, label='z1 Signal')
    
    # Highlight key phases
    z1_mean = df['z_1'].mean()
    z1_std = df['z_1'].std()
    
    # Add horizontal reference lines
    ax2.axhline(y=z1_mean, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Mean')
    ax2.axhspan(z1_mean - z1_std, z1_mean + z1_std, alpha=0.2, color='red', label='±1 Std')
    
    ax2.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    
    # Panel 3: Physical parameter estimates (if available) or trajectory phase analysis
    if has_ensemble_stats:
        ax3.set_xlabel('Episode Time (s)', fontsize=18, fontweight='bold')
        ax3.set_ylabel('COM Estimate (m)', fontsize=18, fontweight='bold')
        ax3.set_title('Physical Parameter Estimation', fontsize=20, fontweight='bold', pad=15)
        ax3.grid(True, alpha=0.3, linewidth=1)
        ax3.tick_params(axis='both', which='major', labelsize=14, width=2, length=6)
        
        # Plot ensemble statistics
        ax3.plot(df['episode_time'], df['theta_ens'], 'g-', linewidth=4, 
                alpha=0.8, label='Ensemble Mean')
        
        # Plot uncertainty as shaded region
        ax3.fill_between(df['episode_time'], 
                        df['theta_ens'] - df['sigma_ens'],
                        df['theta_ens'] + df['sigma_ens'], 
                        alpha=0.3, color='green', label='Ensemble ±1 Std')
        
        # Plot VLM prior if available
        if has_vlm_stats:
            if df['theta_vlm'].nunique() > 1:
                ax3.plot(df['episode_time'], df['theta_vlm'], 'r--', linewidth=3, 
                        alpha=0.8, label='VLM Prior')
            else:
                vlm_theta = df['theta_vlm'].iloc[0]
                vlm_sigma = df['sigma_vlm'].iloc[0]
                ax3.axhline(y=vlm_theta, color='red', linestyle='--', linewidth=3,
                           alpha=0.8, label=f'VLM theta={vlm_theta:.3f}')
                ax3.axhspan(vlm_theta - vlm_sigma, vlm_theta + vlm_sigma, 
                           alpha=0.2, color='red', label=f'VLM ±Std')
        
        ax3.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
        
    else:
        # Alternative: Show speed/acceleration analysis
        ax3.set_xlabel('Episode Time (s)', fontsize=18, fontweight='bold')
        ax3.set_ylabel('End-Effector Speed (m/s)', fontsize=18, fontweight='bold')
        ax3.set_title('Manipulation Dynamics', fontsize=20, fontweight='bold', pad=15)
        ax3.grid(True, alpha=0.3, linewidth=1)
        ax3.tick_params(axis='both', which='major', labelsize=14, width=2, length=6)
        
        # Calculate end-effector speed
        dt = np.diff(df['episode_time'])
        dx = np.diff(df['ee_x'])
        dy = np.diff(df['ee_y'])
        speed = np.sqrt(dx**2 + dy**2) / dt
        
        # Smooth the speed signal with simple moving average
        def moving_average(data, window_size=5):
            return np.convolve(data, np.ones(window_size)/window_size, mode='same')
        
        speed_smooth = moving_average(speed, window_size=5)
        
        ax3.plot(df['episode_time'][1:], speed_smooth, 'purple', linewidth=4, 
                alpha=0.8, label='EE Speed')
        
        # Add mean speed line
        mean_speed = np.mean(speed_smooth)
        ax3.axhline(y=mean_speed, color='orange', linestyle='--', linewidth=2, 
                   alpha=0.8, label=f'Mean Speed: {mean_speed:.3f} m/s')
        
        ax3.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    
    # Make spines thicker for all subplots
    for ax in [ax1, ax2, ax3]:
        for spine in ax.spines.values():
            spine.set_linewidth(2)
    
    # Add overall figure title
    fig.suptitle(f'T-Block Manipulation Analysis: {formatted_log_name}', 
                fontsize=24, fontweight='bold', y=0.98)
    
    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)  # Make room for main title
    
    # Add performance metrics text
    total_time = df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]
    final_pos_error = np.sqrt((last_row['obj_x'] - (first_row['target_x'] if 'target_x' in df.columns else 0))**2 + 
                             (last_row['obj_y'] - (first_row['target_y'] if 'target_y' in df.columns else 0))**2)
    
    metrics_text = f"Duration: {total_time:.1f}s"
    if 'target_x' in df.columns:
        metrics_text += f" | Final Error: {final_pos_error*100:.1f}cm"
    
    fig.text(0.5, 0.02, metrics_text, ha='center', va='bottom', 
            fontsize=16, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.9))
    
    # Save the figure
    if output_path:
        plt.savefig(output_path, dpi=300, facecolor='white')
        print(f"Publication-ready figure saved to: {output_path}")
    
    return fig

def main():
    parser = argparse.ArgumentParser(description='Generate publication-ready T-block visualization')
    parser.add_argument('--csv_path', type=str, 
                       default='/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-01/full_final_experiments/episode_20250902-012213.csv',
                       help='Path to input CSV file')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Path for output figure (optional)')
    parser.add_argument('--show', action='store_true',
                       help='Display the figure (in addition to saving)')
    
    args = parser.parse_args()
    
    # Generate output path if not provided (save to analysis folder)
    if args.output_path is None:
        filename_base = os.path.splitext(os.path.basename(args.csv_path))[0]
        # Save to analysis folder instead of log folder
        analysis_dir = "/home/maggiewang/Workspace/sim-to-real-rl/analysis"
        os.makedirs(analysis_dir, exist_ok=True)
        args.output_path = os.path.join(analysis_dir, f"{filename_base}_tblock_paper_visualization.png")
    
    # Create the visualization
    fig = create_paper_visualization(args.csv_path, args.output_path)
    
    # Show if requested
    if args.show:
        plt.show()

if __name__ == "__main__":
    main()