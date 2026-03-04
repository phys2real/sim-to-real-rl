import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import LineCollection
import os
from scipy.spatial.transform import Rotation

# File path - update this to your CSV file
# file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com4/2025-08-15_22-29-23/eval_z_encodings.csv'
# file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower/2025-08-17_18-14-01/eval_z_encodings.csv'
# file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower/2025-08-17_18-14-01/eval_z_encodings_weightat0.1m.csv'
# file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com_slower/2025-08-19_14-18-52/eval_z_encodings_weightat0.1m_rma.csv'

# file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/xarm_tblock_push_com/rma/phase2_20250825_145551/eval_z_encodings.csv'
# file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/xarm_tblock_push_com/rma/phase2_20250825_234323/eval_z_encodings.csv'
file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/xarm_tblock_push_com/rma/phase1_20250825_004022/eval_z_encodings.csv'

# Read the CSV
df = pd.read_csv(file_path)

# Optional: Filter to specific time range
# df = df[df["step"] <= 55]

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

# Set up the figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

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
ax2.plot(df['step'], df['z_pred_0'], 'gray', alpha=0.3, linewidth=1)
z_highlight, = ax2.plot([], [], 'b-', linewidth=2)
z_current, = ax2.plot([], [], 'bo', markersize=8)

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
        
        trail_time = df['step'].iloc[max(0, frame - len(ee_trail_x) + 1):frame + 1]
        ee_line_collection, _ = plot_colored_line(ax1, np.array(ee_trail_x), 
                                                  np.array(ee_trail_y), 
                                                  trail_time, cmap_name='Blues', 
                                                  linewidth=2.5)
    
    if len(obj_trail_x) > 1:
        if obj_line_collection is not None:
            obj_line_collection.remove()
        
        trail_time = df['step'].iloc[max(0, frame - len(obj_trail_x) + 1):frame + 1]
        obj_line_collection, _ = plot_colored_line(ax1, np.array(obj_trail_x), 
                                                   np.array(obj_trail_y), 
                                                   trail_time, cmap_name='Oranges', 
                                                   linewidth=2.5)
    
    # Add time markers every 5 seconds
    time_sec = int(np.round(row['step']))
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
        z_highlight.set_data(df['step'].iloc[:frame+1], df['z_pred_0'].iloc[:frame+1])
    z_current.set_data([row['step']], [row['z_pred_0']])
    
    # Update time text and path length
    path_length = compute_ee_path_length()
    time_text.set_text(f'Time: {row["step"]:.2f} steps\nz_pred_0: {row["z_pred_0"]:.4f}\nPath: {path_length:.3f}m')
    
    return [ee_point, target_point, time_text, z_highlight, z_current]

# Calculate interval for real-time playback
if len(df) > 1:
    avg_time_diff = (df['step'].iloc[-1] - df['step'].iloc[0]) / (len(df) - 1)
    interval = avg_time_diff * 1000  # Convert to milliseconds
else:
    interval = 50  # Default 50ms

# IMPORTANT: Set playback_speed to 1.0 for real-time
playback_speed = 1.0  # Keep this at 1.0 for real-time!
interval = interval / playback_speed

print(f"Creating 2D animation with {len(df)} frames...")
print(f"Total duration: {df['step'].iloc[-1] - df['step'].iloc[0]:.2f} seconds")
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
total_duration_seconds = df['step'].iloc[-1] - df['step'].iloc[0]
if total_duration_seconds > 0:
    real_time_fps = len(df) / total_duration_seconds
else:
    real_time_fps = 30  # Default fallback

print(f"Using FPS for real-time playback: {real_time_fps:.2f}")

# Save animation as video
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

# Show the animation in the window
plt.show()