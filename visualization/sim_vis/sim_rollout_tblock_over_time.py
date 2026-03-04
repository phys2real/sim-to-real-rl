import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker

# ------------------- Plotting Setup ------------------- #
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 14,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 13,
    'figure.titlesize': 14
})

# ------------------- Utility Functions ------------------- #
def draw_t_block(ax, x, y, rotation=0, color='blue', alpha=0.7, linewidth=2, fill=True):
    # Original T shape from -1.2 to 1.2 in width, and from -1.5 to 0.6 in height
    # Total width = 2.4, total height = 2.1 → scale to fit 0.2m x 0.2m bounding box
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
                      edgecolor=color, alpha=alpha, linewidth=linewidth)
    ax.add_patch(t_block)


def compute_ee_path_length(df):
    dx = np.diff(df['obs_curr_16'].values)
    dy = np.diff(df['obs_curr_17'].values)
    return np.sum(np.sqrt(dx**2 + dy**2))

def plot_colored_line(ax, x, y, time, cmap_name='viridis', linewidth=2.5):
    """Plots a colored line where color corresponds to `time`."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(time.min(), time.max())
    lc = LineCollection(segments, cmap=cmap_name, norm=norm, linewidth=linewidth)
    lc.set_array(time)
    return ax.add_collection(lc), norm

# ------------------- Load Data ------------------- #
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-142401.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-141804.csv'
# file_path = '/home/maggiewang/Workspace/IsaacLab/logs/rl_games/xarm_push_ik_rel_rma_onefrictionval/2025-07-13_16-49-13/eval_z_encodings.csv'
file_path = '/home/maggiewang/Workspace/IsaacLab/logs/rl_games/xarm_push_ik_rel_rma_onefrictionval/2025-07-16_14-33-24/eval_z_encodings_0.7.csv'
df = pd.read_csv(file_path)

# Filter to only include rows where episode_time <= 39
lower_step = 0
upper_step = 100
df = df[(df["step"] > lower_step) & (df["step"] < upper_step)]

obj_x, obj_y = df['obs_curr_0'].values, df['obs_curr_1'].values
ee_x, ee_y = df['obs_curr_16'].values, df['obs_curr_17'].values
target_x, target_y = df['obs_curr_7'].iloc[0], df['obs_curr_8'].iloc[0]

# episode_time = df['step'].values
# # Shift episode time by lower_step
# episode_time = episode_time - lower_step

episode_time_raw = df['step'].values
episode_time = episode_time_raw - lower_step

# Apply gamma correction
gamma = 0.3  # Try 0.3 if you want even stronger early-step contrast
episode_time_gamma = (episode_time / episode_time.max()) ** gamma

end_rot = 2 * np.arctan2(df['obs_curr_6'].iloc[-1], df['obs_curr_3'].iloc[-1])
ee_path_length = compute_ee_path_length(df)
friction = df['physical_property_0'].iloc[-1]

# ------------------- Plot ------------------- #
fig, ax = plt.subplots(figsize=(10, 5))
color = '#1f77b4'

# # Corrected: lower-right corner (-0.13, 0.21), so lower-left is (-0.13 - 0.28, 0.21)
# sandpaper_rect = plt.Rectangle(
#     (-0.13 - 0.28, 0.21),  # (x, y) of lower-left corner
#     0.28, 0.23,            # width, height
#     color='lightgrey',
#     zorder=0
# )

# # Add label for sandpaper
# ax.text(
#     -0.13 - 0.28 + 0.01, 0.21 + 0.23 + 0.015,  # nudged up a bit
#     "Sandpaper",
#     fontsize=10,
#     color='dimgray',
#     ha='left',
#     va='bottom',
#     zorder=1
# )
# ax.add_patch(sandpaper_rect)

# Select 5s EE markers only
time_seconds = np.round(episode_time).astype(int)
marker_indices = np.where(time_seconds % 5 == 0)[0]
# Clean and correct way to get all 5s-aligned frame indices
marker_indices = np.where((time_seconds % 5 == 0))[0]
unique_times, unique_indices = np.unique(time_seconds[marker_indices], return_index=True)
final_marker_indices = marker_indices[unique_indices]

# Plot time-colored lines first
ee_line, ee_norm = plot_colored_line(ax, -ee_y, ee_x, episode_time_gamma, cmap_name='Blues')
obj_line, obj_norm = plot_colored_line(ax, -obj_y, obj_x, episode_time_gamma, cmap_name='Oranges')

from matplotlib import cm

# Filled markers with color-matched face and slightly darker edge
from matplotlib import colors

cmap = cm.get_cmap('Blues')

# Slightly darken edges for contrast
def darken(color, factor=0.7):
    return np.clip(color[:3] * factor, 0, 1)

marker_times = episode_time[final_marker_indices]
# marker_colors = cmap(ee_norm(marker_times))
marker_times_gamma = (marker_times / episode_time.max()) ** gamma
marker_colors = cmap(ee_norm(marker_times_gamma))
edge_colors = [darken(c) for c in marker_colors]

ax.scatter(-ee_y[final_marker_indices], ee_x[final_marker_indices],
           facecolors=marker_colors, edgecolors='black',
           s=42, linewidth=0.5, marker='o', alpha=1.0, zorder=4)

# T-blocks
draw_t_block(ax, -obj_y[0], obj_x[0], rotation=0, color=color, alpha=1.0, linewidth=2, fill=False)
draw_t_block(ax, -obj_y[-1], obj_x[-1], rotation=end_rot, color=color, alpha=0.8, linewidth=2, fill=True)

# Target marker
ax.scatter(-target_y, target_x, s=280, c='gold', marker='*', edgecolor='black', linewidth=1.1) #, label='Target')

# EE path length annotation
line1 = TextArea("EE path length (↓):", textprops=dict(color='black', fontsize=13, weight='bold'))
line2 = TextArea(f"★Phys2Real = {ee_path_length:.2f}m★", textprops=dict(color='navy', fontsize=13, weight='bold'))
line3 = TextArea(f"Friction = {friction}", textprops=dict(color='black', fontsize=9, weight='bold'))
textbox = VPacker(children=[line1, line2, line3], align="left", pad=0, sep=4)
ab = AnnotationBbox(
    textbox, (0.975, 0.92), xycoords='axes fraction',
    boxcoords="offset points", box_alignment=(1, 1),
    bboxprops=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=1, alpha=0.95),
    frameon=True
)
ax.add_artist(ab)

for idx in final_marker_indices:
    ax.text(-ee_y[idx], ee_x[idx] + 0.015, f"{int(episode_time[idx])}",
            fontsize=8, ha='center', va='bottom', color='black')

ax.scatter(-obj_y[final_marker_indices], obj_x[final_marker_indices],
           facecolors='none', edgecolors='saddlebrown', s=40, linewidth=0.7, marker='o', zorder=4)

# Label object trajectory at same timestamps
for idx in final_marker_indices:
    ax.text(-obj_y[idx], obj_x[idx] - 0.015, f"{int(episode_time[idx])}",
            fontsize=8, ha='center', va='top', color='saddlebrown')

# Axis settings
ax.set_xlabel('y position (m)')
ax.set_ylabel('x position (m)')
ax.set_xlim(-0.45, 0.45)
ax.set_ylim(0.0, 0.65)
ax.set_aspect('equal')
ax.grid(True, alpha=0.25)
ax.legend(loc='upper right', frameon=False, fontsize=11)

# # Ticks for colorbar
# tick_locs = np.arange(0, np.ceil(episode_time.max()) + 1, 10)


# # EE colorbar (rightmost)
# cbar_ax1 = fig.add_axes([0.865, 0.18, 0.02, 0.65])  # [left, bottom, width, height]
# cbar_ee = fig.colorbar(ee_line, cax=cbar_ax1, orientation='vertical', ticks=tick_locs)
# cbar_ee.set_label('Step (EE)', fontsize=11)
# cbar_ee.ax.tick_params(labelsize=8)

# # Object colorbar (left of EE, spaced apart more)
# cbar_ax2 = fig.add_axes([0.79, 0.18, 0.02, 0.65])
# cbar_obj = fig.colorbar(obj_line, cax=cbar_ax2, orientation='vertical', ticks=tick_locs)
# cbar_obj.set_label('Step (Object)', fontsize=11)
# cbar_obj.ax.tick_params(labelsize=8)

# EE colorbar (rightmost)
cbar_ax1 = fig.add_axes([0.865, 0.18, 0.02, 0.65])  # [left, bottom, width, height]
cbar_ee = fig.colorbar(ee_line, cax=cbar_ax1, orientation='vertical')
cbar_ee.set_label('Step (EE)', fontsize=11)
cbar_ee.ax.tick_params(labelsize=8)

# Object colorbar (left of EE)
cbar_ax2 = fig.add_axes([0.79, 0.18, 0.02, 0.65])
cbar_obj = fig.colorbar(obj_line, cax=cbar_ax2, orientation='vertical')
cbar_obj.set_label('Step (Object)', fontsize=11)
cbar_obj.ax.tick_params(labelsize=8)

# ---- Manually set the colorbar ticks to match real steps ----
tick_locs = np.arange(0, np.ceil(episode_time.max()) + 1, 10)
tick_vals = (tick_locs / episode_time.max()) ** gamma  # where they map on the normalized color scale

# Set tick locations and labels
cbar_ee.set_ticks(tick_vals)
cbar_ee.set_ticklabels([str(int(t)) for t in tick_locs])

cbar_obj.set_ticks(tick_vals)
cbar_obj.set_ticklabels([str(int(t)) for t in tick_locs])

# plt.tight_layout()
plt.subplots_adjust(top=0.88, right=0.8)
filename_base = os.path.splitext(os.path.basename(file_path))[0]
output_path = f"{filename_base}_t_block_over_time_{lower_step}_{upper_step}_friction{friction}.png"
plt.savefig(output_path, dpi=600, bbox_inches='tight')
print(f"Saved: {output_path}")