#!/usr/bin/env python3
"""
Animated T-block manipulation visualization for video presentation.
Based on the paper visualization format with updated parameter values and cm units.
Combines the static paper visualization style with animation capabilities.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import LineCollection
import os
import argparse
from scipy.spatial.transform import Rotation

# Set font to PT Sans for consistency
import matplotlib.font_manager as fm
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS55F.ttf')  # Regular
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS75F.ttf')  # Bold
plt.rcParams['font.family'] = 'PT Sans'

# Enable math text rendering for Greek letters
plt.rcParams['mathtext.default'] = 'regular'

def quaternion_to_yaw(qw, qx, qy, qz):
    """Convert quaternion to yaw angle (rotation around z-axis)"""
    return 2 * np.arctan2(qz, qw)

def draw_t_block(ax, x, y, rotation=0, color='blue', alpha=0.7, linewidth=2, fill=True, weight_position='top'):
    """Draw T-block using the exact polygon from reference code with weight marker"""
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
        try:
            ax.current_tblock.remove()
        except (ValueError, AttributeError):
            pass
    
    # Remove old weight elements by clearing patches and texts with specific tags
    for patch in list(ax.patches):
        if hasattr(patch, 'weight_marker') and patch.weight_marker:
            try:
                patch.remove()
            except (ValueError, AttributeError):
                pass
    
    for text in list(ax.texts):
        if hasattr(text, 'weight_text') and text.weight_text:
            try:
                text.remove()
            except (ValueError, AttributeError):
                pass
    
    # Draw polygon
    t_block = Polygon(coords, facecolor=color if fill else 'none',
                      edgecolor=color, alpha=alpha, linewidth=linewidth)
    ax.add_patch(t_block)
    ax.current_tblock = t_block
    
    # Add weight marker - position relative to T-block orientation
    if weight_position == 'top':
        # Place weight marker on the top horizontal bar (relative to T-block orientation)
        weight_rel_x = 0.0  # Center horizontally on the bar
        weight_rel_y = 0.085  # Higher up on the horizontal bar, near the top edge
        weight_color = 'red'
        weight_label = 'W'
    else:  # weight_position == 'bottom'
        # Place weight marker on the bottom vertical stem (relative to T-block orientation)
        weight_rel_x = 0.0  # Center horizontally on the stem
        weight_rel_y = -0.06  # Back to previous correct position
        weight_color = 'orange'
        weight_label = 'W'
    
    # Apply rotation to weight position (same rotation as T-block)
    rot = np.array([[np.cos(rotation), -np.sin(rotation)],
                    [np.sin(rotation),  np.cos(rotation)]])
    weight_rel_pos = np.array([weight_rel_x, weight_rel_y])
    weight_rotated_pos = np.dot(weight_rel_pos, rot.T)
    
    # Translate to final position
    weight_x = x + weight_rotated_pos[0]
    weight_y = y + weight_rotated_pos[1]
    
    # Draw weight marker as a circle with 'W'
    weight_circle = plt.Circle((weight_x, weight_y), 0.015, color=weight_color, 
                              alpha=0.9, zorder=10)
    weight_circle.weight_marker = True  # Tag for removal
    ax.add_patch(weight_circle)
    
    # Add 'W' text
    weight_text = ax.text(weight_x, weight_y, weight_label, ha='center', va='center',
                         fontsize=8, fontweight='bold', color='white', zorder=11)
    weight_text.weight_text = True  # Tag for removal
    
    return t_block

def plot_colored_line(ax, x, y, time, cmap_name='viridis', linewidth=2.5):
    """Plots a colored line where color corresponds to time."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(time.min(), time.max())
    lc = LineCollection(segments, cmap=cmap_name, norm=norm, linewidth=linewidth)
    lc.set_array(time)
    return ax.add_collection(lc), norm

def create_animated_visualization(csv_path, output_path=None, auto_mode=False, weight_position='top'):
    """Create animated visualization with paper formatting"""
    
    file_path = csv_path
    
    # Read the CSV
    df = pd.read_csv(file_path)
    
    # Check if ensemble statistics are available
    has_ensemble_stats = 'theta_ens' in df.columns and 'sigma_ens' in df.columns
    has_vlm_stats = 'theta_vlm' in df.columns and 'sigma_vlm' in df.columns
    
    # Use z_1 for fused estimate (same as static paper script)
    df['fused_theta'] = df['z_1']
    
    print(f"Ensemble stats available: {has_ensemble_stats}")
    print(f"VLM stats available: {has_vlm_stats}")
    
    # Extract log name from file path
    log_name = os.path.basename(file_path).replace('.csv', '')
    if 'episode_' in log_name:
        date_time_str = log_name.replace('episode_', '')
        try:
            date_part = date_time_str[:8]  # YYYYMMDD
            time_part = date_time_str[9:15]  # HHMMSS
            formatted_log_name = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
        except:
            formatted_log_name = date_time_str
    else:
        formatted_log_name = log_name
    
    # Set up the figure with paper formatting (3 subplots for animation)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # Panel 1: Main animation with paper formatting
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlabel('Y Position (m)', fontsize=16, fontweight='bold')
    ax1.set_ylabel('X Position (m)', fontsize=16, fontweight='bold')
    ax1.set_title('T-Block Manipulation Trajectory', fontsize=18, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linewidth=1)
    ax1.set_xlim([-0.5, 0.5])
    ax1.set_ylim([0.0, 0.7])
    ax1.tick_params(axis='both', which='major', labelsize=12, width=2, length=6)
    
    # Panel 2: VLM and Interactive Adaptation Estimates with paper formatting
    ax2.set_xlabel('Episode Time (s)', fontsize=16, fontweight='bold')
    ax2.set_ylabel(r'$\theta$ (Center of Mass in cm)', fontsize=16, fontweight='bold')
    ax2.set_title('VLM and Interactive Adaptation Estimates with Uncertainties', fontsize=18, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linewidth=1)
    ax2.tick_params(axis='both', which='major', labelsize=12, width=2, length=6)
    
    # Panel 3: Fused CoM Estimate with paper formatting
    ax3.set_xlabel('Episode Time (s)', fontsize=16, fontweight='bold')
    ax3.set_ylabel(r'$\theta$ (Center of Mass in cm)', fontsize=16, fontweight='bold')
    ax3.set_title('Fused Center of Mass Estimate', fontsize=18, fontweight='bold', pad=15)
    ax3.grid(True, alpha=0.3, linewidth=1)
    ax3.tick_params(axis='both', which='major', labelsize=12, width=2, length=6)
    
    # Set values based on weight position
    if weight_position == 'top':
        vlm_theta_cm = 4.0  # VLM estimate for weight at top
        vlm_sigma_cm = 1.4  # VLM sigma for weight at top
        ground_truth_cm = 6.1  # GT CoM for weight at top
    else:  # weight_position == 'bottom'
        vlm_theta_cm = 0.76  # VLM estimate for weight at bottom
        vlm_sigma_cm = 1.55  # VLM sigma for weight at bottom
        ground_truth_cm = -0.71  # GT CoM for weight at bottom
    
    # Compute y-axis range to align both parameter plots (convert to cm)
    if has_ensemble_stats:
        fused_min, fused_max = (df['fused_theta'] * 10).min(), (df['fused_theta'] * 10).max()
        ens_min, ens_max = (df['theta_ens'] * 10).min(), (df['theta_ens'] * 10).max()
        
        # Include VLM range and ground truth
        all_values = [fused_min, fused_max, ens_min, ens_max, 
                     vlm_theta_cm - vlm_sigma_cm, vlm_theta_cm + vlm_sigma_cm, ground_truth_cm]
        com_min = min(all_values)
        com_max = max(all_values)
        
        # Add padding
        com_range = com_max - com_min
        com_padding = com_range * 0.1
        shared_ylim = (com_min - com_padding, com_max + com_padding)
    else:
        # Use fused_theta range for both plots (convert to cm)
        fused_min, fused_max = (df['fused_theta'] * 10).min(), (df['fused_theta'] * 10).max()
        fused_range = fused_max - fused_min
        fused_padding = fused_range * 0.1
        shared_ylim = (fused_min - fused_padding, fused_max + fused_padding)
    
    # Set shared y-limits for parameter plots
    ax2.set_ylim(shared_ylim)
    ax3.set_ylim(shared_ylim)
    
    # Set x-axis limits for parameter plots
    time_min, time_max = df['episode_time'].min(), df['episode_time'].max()
    ax2.set_xlim(time_min, time_max)
    ax3.set_xlim(time_min, time_max)
    
    
    
    # Plot static elements in panel 2 (VLM priors and Interactive Adaptation background)
    if has_ensemble_stats and has_vlm_stats:
        # Use VLM values based on weight position
        vlm_theta = vlm_theta_cm
        vlm_sigma = vlm_sigma_cm
        # Create VLM line and shaded region
        vlm_line = ax2.axhline(y=vlm_theta, color='#CC4400', linestyle='--', linewidth=3, alpha=0.8)
        vlm_span = ax2.axhspan(vlm_theta - vlm_sigma, vlm_theta + vlm_sigma, alpha=0.2, color='#CC4400')
        
        # Create custom legend entry combining line and patch
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        vlm_legend_elements = [Line2D([0], [0], color='#CC4400', linestyle='--', linewidth=3, alpha=0.8),
                              Patch(facecolor='#CC4400', alpha=0.2)]
        
        # Plot background Interactive Adaptation uncertainty as shaded region (convert to cm)
        ax2.fill_between(df['episode_time'], 
                        (df['theta_ens'] - df['sigma_ens']) * 10,
                        (df['theta_ens'] + df['sigma_ens']) * 10, 
                        alpha=0.15, color='green', label=r'Interactive Adaptation ±1$\sigma$')
        
        # Create custom legend with VLM combined entry
        handles, labels = ax2.get_legend_handles_labels()
        # Add custom VLM entry
        handles.insert(0, tuple(vlm_legend_elements))
        labels.insert(0, f'VLM $\\theta$={vlm_theta:.1f}cm, $\\sigma$=±{vlm_sigma:.1f}cm')
        ax2.legend(handles, labels, fontsize=18, frameon=True, fancybox=True, shadow=True, loc='lower right')
    
    # Plot static ground truth line in panel 3
    gt_label = f'Ground Truth ({ground_truth_cm:.2f}cm)' if ground_truth_cm < 0 else f'Ground Truth ({ground_truth_cm:.1f}cm)'
    ax3.axhline(y=ground_truth_cm, color='purple', linestyle='--', linewidth=3, alpha=0.8, label=gt_label)
    
    # Make spines thicker for all subplots
    for ax in [ax1, ax2, ax3]:
        for spine in ax.spines.values():
            spine.set_linewidth(2)
    
    # Initialize animation elements
    ee_point, = ax1.plot([], [], 'o', color='blue', markersize=10, zorder=5, label='End-Effector')
    target_point, = ax1.plot([], [], marker='*', color='gold', markersize=15, 
                            markeredgecolor='black', markeredgewidth=1.1, zorder=4, label='Target')
    
    # Add invisible lines for trail legend entries
    ax1.plot([], [], color='blue', linewidth=3, alpha=0.7, label='EE Trajectory')
    ax1.plot([], [], color='#CC4400', linewidth=3, alpha=0.7, label='T-Block Trajectory')
    
    # Add legend to bottom right of first panel
    ax1.legend(loc='lower right', fontsize=18, frameon=True, fancybox=True, shadow=True)
    
    # Initialize trail elements
    ee_trail_x = []
    ee_trail_y = []
    obj_trail_x = []
    obj_trail_y = []
    max_trail_length = 100
    
    # Line collections for trails - initialize as module-level variables
    global ee_line_collection, obj_line_collection
    ee_line_collection = None
    obj_line_collection = None
    
    # Parameter plot elements
    rma_highlight, = ax2.plot([], [], 'g-', linewidth=4, alpha=0.8, label=r'Interactive Adaptation $\theta$')
    fused_highlight, = ax3.plot([], [], 'blue', linewidth=6, alpha=1.0, label=r'$\theta$ Estimate', zorder=20)
    
    # Add legend for panel 3 after defining the fused line
    ax3.legend(fontsize=18, frameon=True, fancybox=True, shadow=True, loc='lower right')
    
    # Time text with paper formatting - horizontal layout at top center
    time_text = ax1.text(0.5, 0.98, '', transform=ax1.transAxes, fontsize=11, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9),
                          verticalalignment='top', horizontalalignment='center')
    
    # Draw initial T-block position as outline
    first_row = df.iloc[0]
    initial_rotation = quaternion_to_yaw(first_row['obj_qw'], first_row['obj_qx'], 
                                        first_row['obj_qy'], first_row['obj_qz'])
    
    initial_tblock = draw_t_block(ax1, -first_row['obj_y'], first_row['obj_x'], 
                                  rotation=initial_rotation, color='lightblue', 
                                  alpha=0.5, linewidth=2, fill=False, weight_position=weight_position)
    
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
    
    def compute_ee_path_length():
        """Compute path length from current trail"""
        if len(ee_trail_x) > 1:
            dx = np.diff(ee_trail_x)
            dy = np.diff(ee_trail_y)
            return np.sum(np.sqrt(dx**2 + dy**2))
        return 0.0
    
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
                    color='darkblue', alpha=0.8, linewidth=2, fill=True, weight_position=weight_position)
        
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
                try:
                    ee_line_collection.remove()
                except (ValueError, AttributeError):
                    pass
            
            start_idx = max(0, frame - len(ee_trail_x) + 1)
            end_idx = min(len(df), frame + 1)
            trail_time = df['episode_time'].iloc[start_idx:end_idx]
            ee_line_collection, _ = plot_colored_line(ax1, np.array(ee_trail_x), 
                                                      np.array(ee_trail_y), 
                                                      trail_time, cmap_name='Blues', 
                                                      linewidth=3)
        
        if len(obj_trail_x) > 1:
            if obj_line_collection is not None:
                try:
                    obj_line_collection.remove()
                except (ValueError, AttributeError):
                    pass
            
            start_idx = max(0, frame - len(obj_trail_x) + 1)
            end_idx = min(len(df), frame + 1)
            trail_time = df['episode_time'].iloc[start_idx:end_idx]
            obj_line_collection, _ = plot_colored_line(ax1, np.array(obj_trail_x), 
                                                       np.array(obj_trail_y), 
                                                       trail_time, cmap_name='Oranges', 
                                                       linewidth=3)
        
        # Add time markers every 10 seconds (matching paper format)
        time_sec = int(np.round(row['episode_time']))
        if time_sec % 10 == 0 and time_sec > 0 and time_sec not in time_markers_added:
            ax1.scatter(-row['ee_y'], row['ee_x'], facecolors='royalblue', 
                       edgecolors='white', s=80, linewidth=2, 
                       marker='o', alpha=1.0, zorder=4)
            ax1.text(-row['ee_y'], row['ee_x'] + 0.025, f"{time_sec}s",
                    fontsize=10, ha='center', va='bottom', color='royalblue', 
                    fontweight='bold')
            
            time_markers_added.add(time_sec)
        
        # Update parameter plots
        if frame > 0:
            if has_ensemble_stats:
                rma_highlight.set_data(df['episode_time'].iloc[:frame+1], df['theta_ens'].iloc[:frame+1] * 10)
            fused_highlight.set_data(df['episode_time'].iloc[:frame+1], df['fused_theta'].iloc[:frame+1] * 10)
            
        
        # Update time text with parameter values - horizontal layout
        path_length = compute_ee_path_length()
        fused_value = row["fused_theta"] * 10  # Convert to cm (z_1 * 10)
        
        if has_ensemble_stats:
            ens_mean = row["theta_ens"] * 10  # Convert to cm
            ens_sigma = row["sigma_ens"] * 10  # Convert to cm
            base_text = f'Time: {row["episode_time"]:.1f}s  |  Path: {path_length:.1f}m  |  Interactive Adaptation: {ens_mean:.1f}±{ens_sigma:.1f}cm  |  Fused: {fused_value:.1f}cm'
        else:
            base_text = f'Time: {row["episode_time"]:.1f}s  |  Path: {path_length:.1f}m  |  Fused: {fused_value:.1f}cm'
            
        time_text.set_text(base_text)
        
        return [ee_point, target_point, time_text, rma_highlight, fused_highlight]
    
    # Calculate interval for sped-up playback (15 seconds total)
    target_duration = 15.0  # Target 15 seconds for video
    actual_duration = df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]
    playback_speed = actual_duration / target_duration  # Speed multiplier
    
    if len(df) > 1:
        avg_time_diff = (df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]) / (len(df) - 1)
        interval = (avg_time_diff * 1000) / playback_speed  # Speed up the interval
    else:
        interval = 50  # Default 50ms
    
    print(f"Creating animated visualization with {len(df)} frames...")
    print(f"Total duration: {df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]:.2f} seconds")
    print(f"Target video duration: {target_duration:.1f} seconds")
    print(f"Playback speed: {playback_speed:.1f}x")
    print(f"Interval between frames: {interval:.2f} ms")
    
    # Create animation
    anim = FuncAnimation(fig, update, frames=len(df), init_func=init,
                        interval=interval, blit=False, repeat=True)
    
    # Calculate FPS for video output (for target duration)
    target_fps = len(df) / target_duration
    
    print(f"Using FPS for {target_duration:.1f}s video: {target_fps:.2f}")
    
    # Save animation as video
    if output_path:
        output_filename = output_path
    else:
        filename_base = os.path.splitext(os.path.basename(file_path))[0]
        # Save to analysis folder
        analysis_dir = "/home/maggiewang/Workspace/sim-to-real-rl/analysis"
        os.makedirs(analysis_dir, exist_ok=True)
        output_filename = os.path.join(analysis_dir, f"{filename_base}_paper_animation.mp4")
    
    # Save as MP4 with correct FPS for target duration
    try:
        writer = FFMpegWriter(fps=target_fps, metadata=dict(artist='Me'), bitrate=2400)
        anim.save(output_filename, writer=writer)
        print(f"Animation saved as {output_filename}")
        print(f"Video duration: {target_duration:.1f} seconds")
    except Exception as e:
        print(f"Could not save as MP4: {e}")
        print("Make sure ffmpeg is installed: sudo apt-get install ffmpeg")
        
        # Try saving as GIF as fallback
        try:
            output_filename_gif = output_filename.replace('.mp4', '.gif')
            gif_fps = min(10, target_fps)
            anim.save(output_filename_gif, writer='pillow', fps=gif_fps)
            print(f"Animation saved as {output_filename_gif} instead (at {gif_fps:.1f} fps)")
        except Exception as e2:
            print(f"Could not save as GIF either: {e2}")
    
    # Adjust layout to prevent overlap
    plt.tight_layout()
    
    # Show the animation (unless in auto mode)
    if not auto_mode:
        plt.show()
    
    return anim, fig

def main():
    parser = argparse.ArgumentParser(description='Generate animated T-block visualization for video')
    parser.add_argument('--csv_path', type=str, 
                       default='/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA_COM/09-05/episode_20250905-133633.csv',
                       help='Path to input CSV file')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Path for output animation file (optional)')
    parser.add_argument('--auto_mode', action='store_true',
                       help='Run in automatic mode (no display, just save)')
    parser.add_argument('--weight_position', type=str, choices=['top', 'bottom'], default='top',
                       help='Weight position: top or bottom (default: top)')
    
    args = parser.parse_args()
    
    # Create the animated visualization
    anim, fig = create_animated_visualization(args.csv_path, args.output_path, args.auto_mode, args.weight_position)

if __name__ == "__main__":
    main()