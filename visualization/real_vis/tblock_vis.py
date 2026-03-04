import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

# Set font sizes for publication
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 14,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 13,
    'figure.titlesize': 14
})

# Load the uploaded CSV files
df_phys2real = pd.read_csv('/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK/plastic_orientation_04_16/Phys2Real/episode_20250416-120842.csv')
df_dr = pd.read_csv('/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK/plastic_orientation_04_16/DR/episode_20250416-141857.csv')

def draw_t_block(ax, x, y, rotation=0, size=0.03, color='blue', alpha=0.7, linewidth=2, fill=True):
    t_coords = np.array([
        [-1.2, 0.6], [1.2, 0.6], [1.2, 0.1], [0.3, 0.1],
        [0.3, -1.5], [-0.3, -1.5], [-0.3, 0.1], [-1.2, 0.1], [-1.2, 0.6]
    ])
    min_xy = t_coords.min(axis=0)
    max_xy = t_coords.max(axis=0)
    center_offset = (min_xy + max_xy) / 2
    t_coords = (t_coords - center_offset) * size
    cos_r, sin_r = np.cos(rotation), np.sin(rotation)
    rotation_matrix = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    rotated_coords = np.dot(t_coords, rotation_matrix.T)
    rotated_coords[:, 0] += x
    rotated_coords[:, 1] += y
    t_block = Polygon(rotated_coords, facecolor=color if fill else 'none',
                      edgecolor=color, alpha=alpha, linewidth=linewidth)
    ax.add_patch(t_block)

def compute_ee_path_length(df):
    ee_x, ee_y = df['ee_x'].values, df['ee_y'].values
    diffs = np.sqrt(np.diff(ee_x)**2 + np.diff(ee_y)**2)
    return np.sum(diffs)

fig, ax = plt.subplots(figsize=(8, 5))

def extract(df):
    return df['obj_x'].values, df['obj_y'].values, df['ee_x'].values, df['ee_y'].values, df['target_x'].iloc[0], df['target_y'].iloc[0]

obj_x1, obj_y1, ee_x1, ee_y1, target_x1, target_y1 = extract(df_phys2real)
obj_x2, obj_y2, ee_x2, ee_y2, target_x2, target_y2 = extract(df_dr)

color1 = '#1f77b4'
color2 = '#d8474f'

# Trajectories
ax.plot(-obj_y2, obj_x2, color=color2, linestyle=':', linewidth=2, alpha=0.7, label='DR object traj.')
ax.plot(-obj_y1, obj_x1, color=color1, linestyle=':', linewidth=2, alpha=0.7, label='Phys2Real object traj.')
# ax.plot(-ee_y2, ee_x2, color=color2, linestyle='-', linewidth=2.5, alpha=0.9, label='DR end-effector traj.')
# ax.plot(-ee_y1, ee_x1, color=color1, linestyle='-', linewidth=2.5, alpha=0.9, label='Phys2Real end-effector traj.')

# More aggressive fading: from 0.2 to 1.0

# DR fade (more visible, smoother fade from 0.5 to 1.0)
for i in range(1, len(ee_x2)):
    alpha = 0.5 + 0.5 * (i / len(ee_x2))
    ax.plot([-ee_y2[i-1], -ee_y2[i]], [ee_x2[i-1], ee_x2[i]],
            color=color2, linewidth=2.5, alpha=alpha)

# Phys2Real fade (same)
for i in range(1, len(ee_x1)):
    alpha = 0.5 + 0.5 * (i / len(ee_x1))
    ax.plot([-ee_y1[i-1], -ee_y1[i]], [ee_x1[i-1], ee_x1[i]],
            color=color1, linewidth=2.5, alpha=alpha)


# Legend handles
ax.plot([], [], color=color2, linewidth=2.5, label='DR end-effector traj.')
ax.plot([], [], color=color1, linewidth=2.5, label='Phys2Real end-effector traj.')



# T-blocks (draw DR first, then Phys2Real)
draw_t_block(ax, -obj_y2[0], obj_x2[0], rotation=0, size=0.0375, color=color2, alpha=1.0, linewidth=2, fill=False)
draw_t_block(ax, -obj_y1[0], obj_x1[0], rotation=0, size=0.0375, color=color1, alpha=1.0, linewidth=2, fill=False)

end_rot2 = 2 * np.arctan2(df_dr['obj_qz'].iloc[-1], df_dr['obj_qw'].iloc[-1])
end_rot1 = 2 * np.arctan2(df_phys2real['obj_qz'].iloc[-1], df_phys2real['obj_qw'].iloc[-1])

draw_t_block(ax, -obj_y2[-1], obj_x2[-1], rotation=end_rot2, size=0.0375, color=color2, alpha=0.8, linewidth=2, fill=True)
draw_t_block(ax, -obj_y1[-1], obj_x1[-1], rotation=end_rot1, size=0.0375, color=color1, alpha=0.8, linewidth=2, fill=True)

# Target
# ax.scatter(-target_y1, target_x1, s=150, c='gold', marker='*', edgecolor='black', linewidth=1.2, label='Target')
ax.scatter(-target_y1, target_x1, s=300, c='gold', marker='*', edgecolor='black', linewidth=1.2, label='Target')


# EE Path Length
length1 = compute_ee_path_length(df_phys2real)
length2 = compute_ee_path_length(df_dr)

# EE Path Length with aligned color-coded text
length1 = compute_ee_path_length(df_phys2real)
length2 = compute_ee_path_length(df_dr)
# props = dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray', linewidth=1.5)

from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker


# Build individual text lines
line1 = TextArea("EE path length (↓):", textprops=dict(color='black', fontsize=14, weight='bold'))
line2 = TextArea(f"★Phys2Real = {length1:.2f}m★", textprops=dict(color=color1, fontsize=14, weight='bold'))
line3 = TextArea(f"DR = {length2:.2f}m", textprops=dict(color=color2, fontsize=14, weight='bold'))

# Stack vertically
textbox = VPacker(children=[line1, line2, line3], align="left", pad=0, sep=5)

# Create annotated box
ab = AnnotationBbox(
    textbox, (0.975, 0.64), xycoords='axes fraction',
    boxcoords="offset points", box_alignment=(1, 1),
    bboxprops=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=1.5, alpha=0.95),
    frameon=True
)

ax.add_artist(ab)



# Axes and layout
ax.set_xlabel('y position (m)', fontsize=14)
ax.set_ylabel('x position (m)', fontsize=14)
ax.set_xlim(-0.45, 0.45)
ax.set_ylim(0.2, 0.65)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)

# Legend
# ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), ncol=3, frameon=False)
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, 1.25),
    ncol=3,
    frameon=False,
    handletextpad=0.5,   # spacing between legend symbol and text
    columnspacing=1.0    # spacing between columns (lower = tighter)
)

plt.tight_layout()
plt.subplots_adjust(top=0.9)

# Save
output_path = "t_block_comparison_no_overlap.png"
plt.savefig(output_path, dpi=800, bbox_inches='tight')
print(f"Plot saved to: {output_path}")
