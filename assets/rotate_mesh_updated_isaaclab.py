import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

# Replace with your actual file path
mesh_path = "diffusion_tblock/PartStudio1.obj"  # Update this to the correct path
mesh = trimesh.load(mesh_path)

# # Quaternion from simulation (w, x, y, z)
# sim_quaternion_wxyz = np.array([0.5, 0.5, 0.5, 0.5])

# # Convert to (x, y, z, w) format for scipy
# sim_quaternion_xyzw = np.array([
#     sim_quaternion_wxyz[1],  # x
#     sim_quaternion_wxyz[2],  # y
#     sim_quaternion_wxyz[3],  # z
#     sim_quaternion_wxyz[0]   # w
# ])

# # Convert quaternion to rotation matrix
# rotation_matrix = R.from_quat(sim_quaternion_xyzw).as_matrix()
# inverse_rotation_matrix = rotation_matrix.T

# # Convert to 4x4 transformation matrix (homogeneous coordinates)
# transformation_matrix = np.eye(4)
# transformation_matrix[:3, :3] = rotation_matrix  # Insert rotation

# # Apply rotation to the mesh
# mesh.apply_transform(transformation_matrix)

rotation_x_90 = R.from_euler('z', -90, degrees=True).as_matrix()
rotation_y_90 = R.from_euler('x', 180, degrees=True).as_matrix()
# rotation_y_90 = R.from_euler('y', 90, degrees=True).as_matrix()

# Convert to 4x4 homogeneous transformation matrix for rotation
transformation_matrix = np.eye(4)
# transformation_matrix[:3, :3] = rotation_x_90  # Insert rotation
# Rotate around y-axis
transformation_matrix[:3, :3] = np.dot(rotation_x_90, transformation_matrix[:3, :3])  # Combine rotations
transformation_matrix[:3, :3] = np.dot(rotation_y_90, transformation_matrix[:3, :3])  # Combine rotations

# Shift mesh 7.5cm in the x direction so the center of the mesh is at the origin
# transformation_matrix[0, 1] += 0.075  # Shift in x direction
# Shift in the y direction to center the mesh
# transformation_matrix[0, 2] += 0.075  # Shift in y direction

# Shift mesh -0.005 units now in the z direction
# transformation_matrix[2, 3] += 0.005  # Shift in z direction

# Apply rotation to the mesh
mesh.apply_transform(transformation_matrix)
# mesh.apply_translation([0.075, 0.0, 0.0])
mesh.apply_translation([0.075, 0.0, 0.0])

# Save the rotated mesh
rotated_mesh_path = "diffusion_tblock/big_tblock_rotated_centered_for_updated_isaaclab.obj"
mesh.export(rotated_mesh_path)

# Display the rotated mesh
mesh.show()

print(f"Rotated mesh saved as: {rotated_mesh_path}")
