#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

def parse_csv_data(csv_path, is_weight_bottom=False):
    """Parse CSV data and extract position and orientation errors for each method."""
    
    if is_weight_bottom:
        # Methods for weight bottom dataset
        methods = [
            "DR [-0.35, 0.75]",
            "Phys2Real Oracle [oracle=-0.0714]",
            "RMA-only [history encoder]", 
            "Phys2Real [CoM=0.076, sigma=0.155]",
            "Diffusion Policy"
        ]
        
        # Shorter names for plotting
        method_names = {
            "DR [-0.35, 0.75]": "DR",
            "Phys2Real Oracle [oracle=-0.0714]": "RMA Phase 1 (Oracle)",
            "RMA-only [history encoder]": "RMA-only",
            "Phys2Real [CoM=0.076, sigma=0.155]": "Phys2Real (CoM=0.076, σ=0.155)",
            "Diffusion Policy": "Diffusion Policy"
        }
    else:
        # Methods for weight top dataset  
        methods = [
            "DR [-0.35, 0.75]",
            "Phys2Real / RMA phase 1 [oracle=0.6059]", 
            "RMA-only [history encoder]",
            "Uncertainty-Aware Phys2Real-Adapt [CoM=0.50, sigma=0.12]",
            "Uncertainty-Aware Phys2Real-Adapt [CoM=0.40, sigma=0.14]",
            "Diffusion Policy"
        ]
        
        # Shorter names for plotting
        method_names = {
            "DR [-0.35, 0.75]": "DR",
            "Phys2Real / RMA phase 1 [oracle=0.6059]": "RMA Phase 1 (Oracle)",
            "RMA-only [history encoder]": "RMA-only", 
            "Uncertainty-Aware Phys2Real-Adapt [CoM=0.50, sigma=0.12]": "Phys2Real (CoM=0.50, σ=0.12)",
            "Uncertainty-Aware Phys2Real-Adapt [CoM=0.40, sigma=0.14]": "Phys2Real (CoM=0.40, σ=0.14)",
            "Diffusion Policy": "Diffusion Policy"
        }
    
    # Initialize data storage
    method_data = {method_names[method]: {'pos_errors': [], 'orient_errors': []} for method in methods}

    # Read CSV file
    try:
        df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return method_data
    
    # Process each row
    for _, row in df.iterrows():
        if len(row) < 2:
            continue
        
        # Get method name from first column
        method_name = str(row[0]).strip()
        
        # Check if this row contains a method we're interested in
        for method in methods:
            if method in method_name:
                # Extract position and orientation error data from columns (pos, orient) pairs: (5,6), (9,10), (13,14)
                trial_cols = [(5, 6), (9, 10), (13, 14)]  # (pos_err_col, orient_err_col) pairs
                
                for pos_col, orient_col in trial_cols:
                    if pos_col < len(row) and orient_col < len(row) and pd.notna(row[pos_col]) and pd.notna(row[orient_col]):
                        try:
                            pos_val = float(row[pos_col])
                            orient_val = float(row[orient_col])
                            
                            # Include if position error is valid (convert to cm)
                            if 0 < pos_val < 1:  # Valid position error range (0 to 1m)
                                method_data[method_names[method]]['pos_errors'].append(pos_val * 100)  # Convert m to cm
                                method_data[method_names[method]]['orient_errors'].append(orient_val)  # degrees
                        except (ValueError, TypeError):
                            continue
                break
    
    return method_data

def create_scatter_plot(method_data, output_path=None, title_suffix=""):
    """Create scatter plot with position vs orientation errors with zoomed subplot."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Method-specific color mapping to ensure consistency across plots
    method_colors = {
        "DR": '#1f77b4',  # Blue
        "RMA Phase 1 (Oracle)": '#ff7f0e',  # Orange
        "RMA-only": '#d62728',  # Red
        "Diffusion Policy": '#9467bd',  # Purple (consistent across both plots)
    }
    
    # Phys2Real methods get green/brown, swapped for weight top
    if "Weight at Top" in title_suffix:
        method_colors.update({
            "Phys2Real (CoM=0.50, σ=0.12)": '#8c564b',  # Brown
            "Phys2Real (CoM=0.40, σ=0.14)": '#2ca02c',  # Green
        })
    else:
        method_colors.update({
            "Phys2Real (CoM=0.076, σ=0.155)": '#2ca02c',  # Green
        })
    
    # Plot on both subplots
    axes = [ax1, ax2]
    subplot_titles = [f'Position vs Orientation Error {title_suffix} (Full View)', 
                     f'Position vs Orientation Error {title_suffix} (Zoomed: ≤6cm, ≤15°)']
    
    for ax_idx, ax in enumerate(axes):
        # Add success region (green shaded rectangle)
        success_rect = plt.Rectangle((0, 0), 3, 10, alpha=0.2, facecolor='lightgreen', 
                                    edgecolor='green', linewidth=1, label='Success Region (<3cm, <10°)')
        ax.add_patch(success_rect)
        
        # Plot each method
        for method, data in method_data.items():
            if not data['pos_errors'] or not data['orient_errors']:
                continue
                
            pos_errors = np.array(data['pos_errors'])
            orient_errors = np.array(data['orient_errors'])
            
            # Get method-specific color
            method_color = method_colors.get(method, '#000000')
            
            # Determine marker properties
            marker_size = 80 if "Phys2Real" in method else 50
            marker = 'D' if "Phys2Real" in method else 'o'
            alpha = 0.8 if "Phys2Real" in method else 0.6
            
            # Count successful trials (both position <3cm AND orientation <10°)
            success_mask = (pos_errors < 3) & (orient_errors < 10)
            success_count = np.sum(success_mask)
            success_rate = success_count / len(pos_errors) * 100
            
            # Format legend label (only show on first subplot to avoid duplication)
            if ax_idx == 0:
                if "Phys2Real" in method:
                    legend_label = f"★ {method} (n={len(pos_errors)}, {success_rate:.1f}% success)"
                else:
                    legend_label = f"{method} (n={len(pos_errors)}, {success_rate:.1f}% success)"
            else:
                legend_label = None  # No legend on zoomed plot
            
            # Plot scatter points
            ax.scatter(pos_errors, orient_errors, 
                      color=method_color, s=marker_size, marker=marker,
                      alpha=alpha, label=legend_label, edgecolors='white', linewidth=0.5)
        
        # Add reference lines
        ax.axvline(x=3, color='green', linestyle='--', alpha=0.7, linewidth=1)
        ax.axhline(y=10, color='green', linestyle='--', alpha=0.7, linewidth=1)
        
        # Formatting
        ax.set_xlabel('Position Error (cm)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Orientation Error (degrees)', fontsize=12, fontweight='bold')
        ax.set_title(subplot_titles[ax_idx], fontsize=14, fontweight='bold')
        
        # Set axis limits
        if ax_idx == 0:
            # Full view - show all data
            ax.set_xlim(0, max(25, max([max(data['pos_errors']) if data['pos_errors'] else 0 for data in method_data.values()]) + 2))
            ax.set_ylim(0, max(15, max([max(data['orient_errors']) if data['orient_errors'] else 0 for data in method_data.values()]) + 2))
        else:
            # Zoomed view - focus on good performance region
            ax.set_xlim(0, 6)
            ax.set_ylim(0, 15)
        
        # Grid and legend
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    
    # Tight layout
    plt.tight_layout()
    
    # Save plot
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Scatter plot saved to: {output_path}")
    
    plt.show()
    return fig

def main():
    # Get the directory containing this script
    script_dir = Path(__file__).parent.absolute()
    
    # CSV file paths
    csv_files = [
        ("../aggregate_logs/TBLOCK results for icra 2025(09-11 WEIGHTTOP_withdiffusion).csv", False, "Weight at Top"),
        ("../aggregate_logs/TBLOCK results for icra 2025(TBLOCK_COM - 09-05 WEIGHTLESSBO).csv", True, "Weight at Bottom")
    ]
    
    for csv_file, is_weight_bottom, title_suffix in csv_files:
        csv_path = script_dir / csv_file
        
        if not csv_path.exists():
            print(f"CSV file not found: {csv_path}")
            continue
            
        print("=" * 60)
        print(f"Processing: {title_suffix}")
        print("=" * 60)
        
        # Parse data
        print("Parsing CSV data...")
        method_data = parse_csv_data(csv_path, is_weight_bottom)
        
        # Print summary statistics
        print("\nSummary Statistics:")
        print("=" * 60)
        
        for method, data in method_data.items():
            if data['pos_errors'] and data['orient_errors']:
                pos_errors = np.array(data['pos_errors'])
                orient_errors = np.array(data['orient_errors'])
                
                # Calculate success rate (both criteria)
                success_mask = (pos_errors < 3) & (orient_errors < 10)
                success_rate = np.sum(success_mask) / len(pos_errors) * 100
                
                print(f"\n{method}:")
                print(f"  Total Trials: {len(pos_errors)}")
                print(f"  Position - Mean: {np.mean(pos_errors):.2f}cm, Std: {np.std(pos_errors):.2f}cm")
                print(f"  Orientation - Mean: {np.mean(orient_errors):.1f}°, Std: {np.std(orient_errors):.1f}°")
                print(f"  Combined Success Rate: {success_rate:.1f}%")
        
        # Create scatter plot
        output_filename = f"position_orientation_scatter_{'weightbottom' if is_weight_bottom else 'weighttop'}.png"
        output_path = script_dir / output_filename
        
        create_scatter_plot(method_data, output_path, title_suffix)

if __name__ == "__main__":
    main()