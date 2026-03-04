#!/usr/bin/env python3
"""
Script to analyze the hammer mesh bounding box and extents from the PLY file
"""

import numpy as np
import argparse
from pathlib import Path

def load_ply_mesh(ply_path):
    """Load PLY mesh and extract vertices"""
    try:
        import trimesh
        mesh = trimesh.load(ply_path)
        return mesh.vertices
    except ImportError:
        print("trimesh not available, trying manual PLY parsing...")
        return load_ply_manual(ply_path)

def load_ply_manual(ply_path):
    """Manual PLY parsing if trimesh is not available"""
    vertices = []
    with open(ply_path, 'r') as f:
        lines = f.readlines()
    
    # Find vertex count
    vertex_count = 0
    header_end = 0
    for i, line in enumerate(lines):
        if line.startswith('element vertex'):
            vertex_count = int(line.split()[-1])
        elif line.strip() == 'end_header':
            header_end = i + 1
            break
    
    # Read vertices
    for i in range(header_end, header_end + vertex_count):
        parts = lines[i].strip().split()
        if len(parts) >= 3:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            vertices.append([x, y, z])
    
    return np.array(vertices)

def analyze_hammer_mesh():
    """Analyze hammer mesh bounding box and extents"""
    hammer_path = "/home/maggiewang/Workspace/sim-to-real-rl/assets/hammer/hammer_newisaaclab.ply"
    
    print("=" * 60)
    print("HAMMER MESH ANALYSIS (PLY)")
    print("=" * 60)
    
    if not Path(hammer_path).exists():
        print(f"ERROR: PLY file not found at {hammer_path}")
        return
    
    print(f"PLY File: {hammer_path}")
    print()
    
    try:
        # Load mesh vertices
        vertices = load_ply_mesh(hammer_path)
        print(f"Loaded {len(vertices)} vertices")
        print()
        
        # Calculate bounding box
        min_coords = np.min(vertices, axis=0)
        max_coords = np.max(vertices, axis=0)
        center = (min_coords + max_coords) / 2
        extents = max_coords - min_coords
        
        print("BOUNDING BOX ANALYSIS:")
        print("-" * 40)
        print(f"Min coordinates: [{min_coords[0]:.6f}, {min_coords[1]:.6f}, {min_coords[2]:.6f}]")
        print(f"Max coordinates: [{max_coords[0]:.6f}, {max_coords[1]:.6f}, {max_coords[2]:.6f}]")
        print(f"Center:          [{center[0]:.6f}, {center[1]:.6f}, {center[2]:.6f}]")
        print(f"Extents (WxHxD): [{extents[0]:.6f}, {extents[1]:.6f}, {extents[2]:.6f}]")
        print()
        
        print("DIMENSIONS (meters):")
        print("-" * 40)
        print(f"X (width):  {extents[0]:.6f} m = {extents[0]*100:.2f} cm")
        print(f"Y (height): {extents[1]:.6f} m = {extents[1]*100:.2f} cm") 
        print(f"Z (depth):  {extents[2]:.6f} m = {extents[2]*100:.2f} cm")
        print()
        
        print("EXTENTS FROM ORIGIN:")
        print("-" * 40)
        print(f"X range: {min_coords[0]:.6f} to {max_coords[0]:.6f}")
        print(f"Y range: {min_coords[1]:.6f} to {max_coords[1]:.6f}")
        print(f"Z range: {min_coords[2]:.6f} to {max_coords[2]:.6f}")
        print()
        
        # Test different scales
        print("SCALED DIMENSIONS:")
        print("-" * 60)
        scales_to_test = [0.095, 0.100, 0.105, 0.110, 0.115]
        print(f"{'Scale':<8} {'X(cm)':<8} {'Y(cm)':<8} {'Z(cm)':<8} {'Volume(cm³)':<12}")
        print("-" * 60)
        
        for scale in scales_to_test:
            scaled_extents = extents * scale * 100  # Convert to cm
            volume = np.prod(scaled_extents)
            print(f"{scale:<8.3f} {scaled_extents[0]:<8.2f} {scaled_extents[1]:<8.2f} {scaled_extents[2]:<8.2f} {volume:<12.1f}")
        
        print()
        print("COMPARISON WITH YOUR REAL HAMMER (30cm x 12cm x 4cm):")
        print("-" * 60)
        real_dims = np.array([30.0, 12.0, 4.0])  # cm (X x Y x Z)
        mesh_dims_cm = extents * 100  # Convert mesh to cm
        
        required_scales = real_dims / mesh_dims_cm
        print(f"Required scales to match real hammer:")
        print(f"  X scale: {real_dims[0]:.1f}cm / {mesh_dims_cm[0]:.1f}cm = {required_scales[0]:.3f}")
        print(f"  Y scale: {real_dims[1]:.1f}cm / {mesh_dims_cm[1]:.1f}cm = {required_scales[1]:.3f}")
        print(f"  Z scale: {real_dims[2]:.1f}cm / {mesh_dims_cm[2]:.1f}cm = {required_scales[2]:.3f}")
        print(f"  Average scale: {np.mean(required_scales):.3f}")
        print()
        
        # Show current config scale effects
        current_scale = 0.105
        print(f"CURRENT CONFIG (scale={current_scale}):")
        print("-" * 40)
        current_dims = extents * current_scale * 100
        print(f"Scaled dimensions: {current_dims[0]:.2f} x {current_dims[1]:.2f} x {current_dims[2]:.2f} cm")
        print(f"vs Real hammer:    {real_dims[0]:.1f} x {real_dims[1]:.1f} x {real_dims[2]:.1f} cm")
        diff = current_dims - real_dims
        print(f"Difference:        {diff[0]:+.2f} x {diff[1]:+.2f} x {diff[2]:+.2f} cm")
        
    except Exception as e:
        print(f"Error analyzing mesh: {e}")
        print("\nTrying to install trimesh for better mesh handling...")
        print("pip install trimesh")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze hammer mesh bounding box and extents")
    args = parser.parse_args()
    
    analyze_hammer_mesh()