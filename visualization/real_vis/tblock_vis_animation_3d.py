import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os
from scipy.spatial.transform import Rotation

# File path - update this to your CSV file
file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-163701.csv'

# Read the CSV
df = pd.read_csv(file_path)

# Optional: Filter to specific time range
# df = df[df["episode_time"] <= 55]

def create_tblock_mesh(position, quaternion, scale=0.05):
    """Create T-block mesh at given position and orientation"""
    # Define T-block vertices in local coordinates
    # Horizontal part of T
    h_width = scale * 3
    h_height = scale
    h_depth = scale
    
    # Vertical part of T
    v_width = scale
    v_height = scale * 2
    v_depth = scale
    
    # Vertices for horizontal part (top of T)
    h_vertices = np.array([
        [-h_width/2, -h_height/2, -h_depth/2],
        [h_width/2, -h_height/2, -h_depth/2],
        [h_width/2, h_height/2, -h_depth/2],
        [-h_width/2, h_height/2, -h_depth/2],
        [-h_width/2, -h_height/2, h_depth/2],
        [h_width/2, -h_height/2, h_depth/2],
        [h_width/2, h_height/2, h_depth/2],
        [-h_width/2, h_height/2, h_depth/2]
    ])
    
    # Vertices for vertical part (stem of T)
    v_vertices = np.array([
        [-v_width/2, -h_height/2 - v_height, -v_depth/2],
        [v_width/2, -h_height/2 - v_height, -v_depth/2],
        [v_width/2, -h_height/2, -v_depth/2],
        [-v_width/2, -h_height/2, -v_depth/2],
        [-v_width/2, -h_height/2 - v_height, v_depth/2],
        [v_width/2, -h_height/2 - v_height, v_depth/2],
        [v_width/2, -h_height/2, v_depth/2],
        [-v_width/2, -h_height/2, v_depth/2]
    ])
    
    # Apply rotation using quaternion [qw, qx, qy, qz]
    r = Rotation.from_quat([quaternion[1], quaternion[2], quaternion[3], quaternion[0]])
    h_vertices_rot = r.apply(h_vertices)
    v_vertices_rot = r.apply(v_vertices)
    
    # Translate to position
    h_vertices_final = h_vertices_rot + position
    v_vertices_final = v_vertices_rot + position
    
    # Define faces for both parts
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7],  # top and bottom
        [0, 1, 5, 4], [2, 3, 7, 6],  # front and back
        [0, 3, 7, 4], [1, 2, 6, 5]   # left and right
    ]
    
    h_faces = [[h_vertices_final[j] for j in faces[i]] for i in range(6)]
    v_faces = [[v_vertices_final[j] for j in faces[i]] for i in range(6)]
    
    return h_faces + v_faces

# Set up the figure and 3D axis
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Initialize plot elements
tblock_collection = None
ee_point = None
target_point = None
time_text = None
trail_ee = None
trail_obj = None

# Store trail points
ee_trail_points = []
obj_trail_points = []
max_trail_length = 50  # Number of trail points to keep

def init():
    """Initialize animation"""
    global tblock_collection, ee_point, target_point, time_text, trail_ee, trail_obj
    
    ax.clear()
    
    # Set axis labels and limits
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Set axis limits based on data range
    margin = 0.1
    ax.set_xlim([df['obj_x'].min() - margin, df['obj_x'].max() + margin])
    ax.set_ylim([df['obj_y'].min() - margin, df['obj_y'].max() + margin])
    ax.set_zlim([0, max(df['obj_z'].max(), df['ee_z'].max()) + margin])
    
    # Initialize empty collections
    tblock_collection = Poly3DCollection([], alpha=0.7, facecolor='blue', edgecolor='darkblue')
    ax.add_collection3d(tblock_collection)
    
    # Initialize end-effector point
    ee_point, = ax.plot([], [], [], 'ro', markersize=10, label='End Effector')
    
    # Initialize target point
    target_point, = ax.plot([], [], [], 'g^', markersize=12, alpha=0.5, label='Target')
    
    # Initialize trails
    trail_ee, = ax.plot([], [], [], 'r-', alpha=0.3, linewidth=1)
    trail_obj, = ax.plot([], [], [], 'b-', alpha=0.3, linewidth=1)
    
    # Add time text
    time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=12)
    
    # Add legend
    ax.legend(loc='upper right')
    
    # Set viewing angle
    ax.view_init(elev=20, azim=45)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add ground plane reference
    xx, yy = np.meshgrid(np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 2),
                         np.linspace(ax.get_ylim()[0], ax.get_ylim()[1], 2))
    ax.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.1, color='gray')
    
    return tblock_collection, ee_point, target_point, time_text, trail_ee, trail_obj

def update(frame):
    """Update animation for each frame"""
    global tblock_collection, ee_trail_points, obj_trail_points
    
    row = df.iloc[frame]
    
    # Update T-block
    position = [row['obj_x'], row['obj_y'], row['obj_z']]
    quaternion = [row['obj_qw'], row['obj_qx'], row['obj_qy'], row['obj_qz']]
    tblock_faces = create_tblock_mesh(position, quaternion)
    tblock_collection.set_verts(tblock_faces)
    
    # Update end-effector
    ee_point.set_data([row['ee_x']], [row['ee_y']])
    ee_point.set_3d_properties([row['ee_z']])
    
    # Update target
    target_point.set_data([row['target_x']], [row['target_y']])
    target_point.set_3d_properties([row['target_z']])
    
    # Update trails
    ee_trail_points.append([row['ee_x'], row['ee_y'], row['ee_z']])
    obj_trail_points.append([row['obj_x'], row['obj_y'], row['obj_z']])
    
    # Keep only recent trail points
    if len(ee_trail_points) > max_trail_length:
        ee_trail_points.pop(0)
    if len(obj_trail_points) > max_trail_length:
        obj_trail_points.pop(0)
    
    # Update trail lines
    if len(ee_trail_points) > 1:
        ee_trail_array = np.array(ee_trail_points)
        trail_ee.set_data(ee_trail_array[:, 0], ee_trail_array[:, 1])
        trail_ee.set_3d_properties(ee_trail_array[:, 2])
    
    if len(obj_trail_points) > 1:
        obj_trail_array = np.array(obj_trail_points)
        trail_obj.set_data(obj_trail_array[:, 0], obj_trail_array[:, 1])
        trail_obj.set_3d_properties(obj_trail_array[:, 2])
    
    # Update time text
    time_text.set_text(f'Time: {row["episode_time"]:.2f}s')
    
    # Optional: Rotate view slightly for better visualization
    # ax.view_init(elev=20, azim=45 + frame * 0.5)
    
    return tblock_collection, ee_point, target_point, time_text, trail_ee, trail_obj

# Create animation
# Calculate interval for real-time playback (milliseconds between frames)
if len(df) > 1:
    avg_time_diff = (df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]) / (len(df) - 1)
    interval = avg_time_diff * 1000  # Convert to milliseconds
else:
    interval = 50  # Default 50ms

# Reduce frames for faster processing (optional)
# You can uncomment this to sample every nth frame for faster rendering
# df = df.iloc[::2]  # Take every 2nd frame
# interval *= 2  # Adjust interval accordingly

print(f"Creating animation with {len(df)} frames...")
print(f"Total duration: {df['episode_time'].iloc[-1] - df['episode_time'].iloc[0]:.2f} seconds")
print(f"Interval between frames: {interval:.2f} ms")

anim = FuncAnimation(fig, update, frames=len(df), init_func=init,
                    interval=interval, blit=False, repeat=True)

# Save animation as video
filename_base = os.path.splitext(os.path.basename(file_path))[0]
output_filename = f"{filename_base}_animation.mp4"

# Save as MP4 (requires ffmpeg)
try:
    writer = FFMpegWriter(fps=30, metadata=dict(artist='Me'), bitrate=1800)
    anim.save(output_filename, writer=writer)
    print(f"Animation saved as {output_filename}")
except Exception as e:
    print(f"Could not save as MP4: {e}")
    print("Make sure ffmpeg is installed: sudo apt-get install ffmpeg")
    
    # Try saving as GIF as fallback
    try:
        output_filename_gif = f"{filename_base}_animation.gif"
        anim.save(output_filename_gif, writer='pillow', fps=10)
        print(f"Animation saved as {output_filename_gif} instead")
    except Exception as e2:
        print(f"Could not save as GIF either: {e2}")

# Show the animation in the window
plt.show()