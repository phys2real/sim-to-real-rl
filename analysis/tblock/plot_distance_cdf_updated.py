#!/usr/bin/env python3
"""
Generate CDF-style plot showing number of trials vs position error distance
for different methods, aggregating across all angles.
Updated version with new method names and ordering to match table.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re
from scipy.interpolate import interp1d

# Set font to PT Sans for consistency  
import matplotlib.font_manager as fm
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS55F.ttf')  # Regular
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS75F.ttf')  # Bold
plt.rcParams['font.family'] = 'PT Sans'

def parse_csv_data(csv_path):
    """Parse the CSV file and extract position error data for each method."""
    
    # Read the CSV file
    df = pd.read_csv(csv_path, header=None)
    
    # Dictionary to store data for each method
    method_data = {}
    
    # Check which dataset this is based on filename
    is_weight_bottom = "WEIGHTLESSBO" in str(csv_path).upper() or "weight at bottom" in str(csv_path).lower() or "weightlessbo" in str(csv_path).lower()
    
    if is_weight_bottom:
        # Methods for weight bottom dataset (order from table)
        methods = [
            "Phys2Real [CoM=0.076, sigma=0.155]",
            "RMA phase 1 [VLM=0.076]",
            "RMA phase 1 [privileged=-0.0714]",
            "RMA-only [history encoder]",
            "DR [-0.35, 0.75]",
            "Diffusion Policy"
        ]
        
        # Updated names for plotting (matching table order)
        method_names = {
            "Phys2Real [CoM=0.076, sigma=0.155]": "★ Phys2Real",
            "RMA phase 1 [VLM=0.076]": "Physics-conditioned [VLM]", 
            "RMA phase 1 [privileged=-0.0714]": "Physics-conditioned [privileged]",
            "RMA-only [history encoder]": "RMA-only",
            "DR [-0.35, 0.75]": "DR",
            "Diffusion Policy": "Diffusion Policy"
        }
    else:
        # Methods for weight top dataset (order from table)
        methods = [
            "Phys2Real [CoM=0.40, sigma=0.14]",
            "RMA phase 1 [VLM=0.40]",
            "RMA phase 1 [privileged=0.6059]",
            "RMA-only [history encoder]",
            "DR [-0.35, 0.75]",
            "Diffusion Policy"
        ]
        
        # Updated names for plotting (matching table order)
        method_names = {
            "Phys2Real [CoM=0.40, sigma=0.14]": "★ Phys2Real",
            "RMA phase 1 [VLM=0.40]": "Physics-conditioned [VLM]",
            "RMA phase 1 [privileged=0.6059]": "Physics-conditioned [privileged]",
            "RMA-only [history encoder]": "RMA-only",
            "DR [-0.35, 0.75]": "DR",
            "Diffusion Policy": "Diffusion Policy"
        }
    
    # Initialize data storage
    for method in methods:
        method_data[method_names[method]] = []
    
    # Skip summary statistics (rows after "Method" header)
    stop_parsing = False
    
    # Iterate through rows to find method data
    for idx, row in df.iterrows():
        if pd.isna(row[0]):
            continue
            
        method_name = str(row[0]).strip()
        
        # Stop parsing when we hit the summary section
        if "Method" in method_name and "TOTAL" in str(row[2]):
            stop_parsing = True
            break
            
        if stop_parsing:
            break
        
        # Skip header rows and angle labels
        if any(x in method_name.lower() for x in ["weight at top", "initial", "inital", "deg", "position error"]):
            continue
            
        # Check if this row contains a method we're interested in
        for method in methods:
            if method in method_name:
                # Extract position error data from columns 5, 9, 13 (individual trials)
                # Only include trials where orientation error <= 10 degrees
                pos_errors = []
                trial_cols = [(5, 6), (9, 10), (13, 14)]  # (pos_err_col, orient_err_col) pairs
                
                for pos_col, orient_col in trial_cols:
                    if pos_col < len(row) and orient_col < len(row) and pd.notna(row[pos_col]) and pd.notna(row[orient_col]):
                        try:
                            pos_val = float(row[pos_col])
                            orient_val = float(row[orient_col])
                            
                            # Filter out misleading cases: position success but orientation failure
                            # Include if: (pos_error >= 3cm) OR (pos_error < 3cm AND orient_error <= 10°)
                            pos_success = pos_val < 0.03  # 3cm threshold
                            orient_success = orient_val <= 10.0
                            
                            # Only exclude if position succeeded but orientation failed
                            if 0 < pos_val < 1 and not (pos_success and not orient_success):
                                pos_errors.append(pos_val * 100)  # Convert m to cm
                        except (ValueError, TypeError):
                            continue
                
                if pos_errors:
                    method_data[method_names[method]].extend(pos_errors)
                break
    
    return method_data

def create_cdf_plot(method_data, output_path=None, title_suffix=""):
    """Create CDF-style step plot with appropriate zoom level and custom ordering."""
    
    # Determine zoom level based on dataset
    zoom_cm = 5.0 if "Weight at Bottom" in title_suffix else 10.0
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # Method-specific color mapping with updated names
    method_colors = {
        "★ Phys2Real": '#2ca02c',  # Green
        "Physics-conditioned [VLM]": '#ff1493',  # Deep pink
        "Physics-conditioned [privileged]": '#ff7f0e',  # Orange
        "RMA-only": '#d62728',  # Red
        "DR": '#1f77b4',  # Blue
        "Diffusion Policy": '#9467bd',  # Purple
    }
    
    # Define plotting order to match table
    plot_order = [
        "★ Phys2Real",
        "Physics-conditioned [VLM]", 
        "Physics-conditioned [privileged]",
        "RMA-only",
        "DR",
        "Diffusion Policy"
    ]
    
    # Plot in reverse order so Phys2Real appears on top (for visual layering)
    for method in reversed(plot_order):
        if method not in method_data or not method_data[method]:
            continue
            
        distances = method_data[method]
        distances_sorted = np.sort(distances)
        
        # Create step function data
        x_vals = []
        y_vals = []
        
        # Start at 0 trials for distance 0
        x_vals.append(0)
        y_vals.append(0)
        
        # Add each distance point (convert to proportions for proper CDF)
        total_trials = len(distances_sorted)
        for j, dist in enumerate(distances_sorted):
            x_vals.append(dist)
            y_vals.append((j + 1) / total_trials)  # Convert to proportion
        
        # Count data points over zoom limit for annotation
        points_over_zoom = np.sum(np.array(distances_sorted) > zoom_cm)
        
        # Get method-specific color
        method_color = method_colors.get(method, '#000000')  # Default to black if method not found
        
        # Determine line thickness and style
        line_width = 10.0 if "★" in method else 5.0
        
        # Line styles - dotted for privileged, solid for others
        line_style = ':' if "privileged" in method else '-'
        
        # Format legend label
        if "★" in method:
            legend_label = f"$\\mathbf{{{method}}}$"
        else:
            legend_label = f"{method}"
        
        # Filter data for zoom level
        x_vals_zoom = [x for x in x_vals if x <= zoom_cm]
        y_vals_zoom = y_vals[:len(x_vals_zoom)]
        
        # Add the zoom boundary point if there's data beyond it
        if points_over_zoom > 0:
            # Find the cumulative probability at zoom level
            prob_at_zoom = np.sum(np.array(distances_sorted) <= zoom_cm) / total_trials
            if x_vals_zoom[-1] < zoom_cm:
                x_vals_zoom.append(zoom_cm)
                y_vals_zoom.append(prob_at_zoom)
        
        # Plot faded step function
        ax.step(x_vals_zoom, y_vals_zoom, where='post', 
                color=method_color, 
                linestyle=line_style, linewidth=3.5, alpha=0.5)
        
        # Add smooth interpolated curve for zoomed view
        distances_under_zoom = [d for d in distances_sorted if d <= zoom_cm]
        if len(distances_under_zoom) > 2:
            proportions_under_zoom = [(j + 1) / total_trials for j, d in enumerate(distances_sorted) if d <= zoom_cm]
            # Remove duplicates for zoomed view too
            unique_x_zoom = []
            unique_y_zoom = []
            for j, dist in enumerate(distances_under_zoom):
                if j == 0 or dist != unique_x_zoom[-1]:
                    unique_x_zoom.append(dist)
                    unique_y_zoom.append(proportions_under_zoom[j])
            
            if len(unique_x_zoom) > 1:
                try:
                    f_zoom = interp1d(unique_x_zoom, unique_y_zoom, kind='linear', bounds_error=False)
                    x_smooth_zoom = np.linspace(min(unique_x_zoom), min(zoom_cm, max(unique_x_zoom)), 100)
                    y_smooth_zoom = f_zoom(x_smooth_zoom)
                    y_smooth_zoom = np.clip(y_smooth_zoom, 0, 1)
                    
                    ax.plot(x_smooth_zoom, y_smooth_zoom, 
                            label=legend_label,
                            color=method_color, 
                            linestyle=line_style, linewidth=line_width, alpha=1.0)
                except:
                    # Fallback to step function if interpolation fails
                    ax.step(x_vals_zoom, y_vals_zoom, where='post', 
                            label=legend_label, 
                            color=method_color, 
                            linestyle=line_style, linewidth=line_width, alpha=1.0)
            else:
                # Fallback to step function for insufficient unique points
                ax.step(x_vals_zoom, y_vals_zoom, where='post', 
                        label=legend_label, 
                        color=method_color, 
                        linestyle=line_style, linewidth=line_width, alpha=1.0)
        else:
            # Fallback to step function for insufficient data
            ax.step(x_vals_zoom, y_vals_zoom, where='post', 
                    label=legend_label, 
                    color=method_color, 
                    linestyle=line_style, linewidth=line_width, alpha=1.0)
    
    # Add success threshold lines
    ax.axvline(x=3.0, color='black', linestyle=':', alpha=1.0, linewidth=4.0, 
                label='Success Threshold (3cm)')
    
    # Add zoom boundary line
    ax.axvline(x=zoom_cm, color='red', linestyle='--', alpha=0.8, linewidth=3.5, 
                label=f'{zoom_cm:.0f}cm Error')
    
    # Styling for the plot
    ax.set_xlabel('Position Error (cm)', fontsize=24, fontweight='bold')
    ax.set_ylabel('Cumulative Probability', fontsize=24, fontweight='bold')
    ax.grid(True, alpha=0.4, linestyle='-', linewidth=1.0)
    ax.tick_params(axis='both', which='major', labelsize=20, width=2, length=8)
    
    # Get handles and labels in the correct order (matching table)
    handles, labels = ax.get_legend_handles_labels()
    
    # Create a mapping from labels to handles
    label_to_handle = dict(zip(labels, handles))
    
    # Define the order we want (matching table order)
    desired_order = [
        "$\\mathbf{★ Phys2Real}$",
        "Physics-conditioned [VLM]",
        "Physics-conditioned [privileged]", 
        "RMA-only",
        "DR",
        "Diffusion Policy",
        "Success Threshold (3cm)",
        f"{zoom_cm:.0f}cm Error"
    ]
    
    # Create ordered handles and labels
    ordered_handles = []
    ordered_labels = []
    for label in desired_order:
        if label in label_to_handle:
            ordered_handles.append(label_to_handle[label])
            ordered_labels.append(label)
    
    # Position legend at bottom right with correct ordering
    ax.legend(ordered_handles, ordered_labels, loc='lower right', fontsize=22, framealpha=0.95)
    
    # Set axis limits (linear scale)
    ax.set_xlim(-0.2, zoom_cm + 0.5)
    ax.set_ylim(0, 1.05)
    
    # Overall title
    fig.suptitle(f'{title_suffix}: Position Error CDF (≤{zoom_cm:.0f}cm)', 
                fontsize=30, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Plot saved to: {output_path}")
    
    plt.show()

def print_summary_stats(method_data):
    """Print summary statistics for each method."""
    print("\\nSummary Statistics:")
    print("=" * 60)
    
    for method, distances in method_data.items():
        if not distances:
            print(f"{method}: No data")
            continue
            
        distances = np.array(distances)
        print(f"\\n{method}:")
        print(f"  Total Trials: {len(distances)}")
        print(f"  Mean Error: {np.mean(distances):.2f}cm")
        print(f"  Std Error: {np.std(distances):.2f}cm")
        print(f"  Min Error: {np.min(distances):.2f}cm")
        print(f"  Max Error: {np.max(distances):.2f}cm")
        print(f"  Success Rate (<3cm): {np.sum(distances < 3.0) / len(distances) * 100:.1f}%")

def main():
    # Process both CSV files
    csv_files = [
        {
            "path": Path("/home/maggiewang/Workspace/sim-to-real-rl/analysis/tblock/TBLOCK results for icra 2025(09-13 WEIGHTTOP_withdiffusi).csv"),
            "output": "position_error_cdf_weighttop_10cm_updated.pdf",
            "title": "Weight at Top"
        },
        {
            "path": Path("/home/maggiewang/Workspace/sim-to-real-rl/analysis/tblock/TBLOCK results for icra 2025(TBLOCK_COM - 09-12 weightlessbo).csv"),
            "output": "position_error_cdf_weightbottom_5cm_updated.pdf", 
            "title": "Weight at Bottom"
        }
    ]
    
    for csv_info in csv_files:
        csv_path = csv_info["path"]
        
        if not csv_path.exists():
            print(f"Error: CSV file not found at {csv_path}")
            continue
        
        print(f"\\n{'='*60}")
        print(f"Processing: {csv_info['title']}")
        print(f"{'='*60}")
        
        # Parse the data
        print("Parsing CSV data...")
        method_data = parse_csv_data(csv_path)
        
        # Print summary statistics
        print_summary_stats(method_data)
        
        # Create the plot
        output_path = csv_path.parent / csv_info["output"]
        create_cdf_plot(method_data, output_path, title_suffix=csv_info['title'])

if __name__ == "__main__":
    main()