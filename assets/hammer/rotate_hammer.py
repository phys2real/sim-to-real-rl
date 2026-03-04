import trimesh
from scipy.spatial.transform import Rotation as R
import numpy as np

# Load the mesh
mesh_path = "assets/hammer/hammer_decimated.ply"
mesh = trimesh.load(mesh_path)

rotation_x_270 = R.from_euler('x', 270, degrees=True).as_matrix()

combined_rotation = rotation_x_270

# Create 4x4 homogeneous transformation matrix
transform_matrix = np.eye(4)
transform_matrix[:3, :3] = combined_rotation

# Define the translation vector
z_offset = -0.205
transform_matrix[:3, 3] = [0, 0, z_offset]  # Translate only along z-axis

# Apply the transformation to the mesh
mesh.apply_transform(transform_matrix)

# Save the rotated mesh
output_path = "assets/hammer/hammer_newisaaclab.ply"
mesh.export(output_path)

print(f"Rotated mesh saved to {output_path}")
