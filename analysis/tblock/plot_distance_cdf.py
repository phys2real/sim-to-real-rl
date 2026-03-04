#!/usr/bin/env python3
"""
Generate CDF-style plot showing number of trials vs position error distance
for different methods, aggregating across all angles.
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
        # Methods for weight bottom dataset (order from CSV)
        methods = [
            "Phys2Real [CoM=0.076, sigma=0.155]",
            "RMA phase 1 [VLM=0.076]",
            "RMA phase 1 [privileged=-0.0714]",
            "RMA-only [history encoder]",
            "DR [-0.35, 0.75]",
            "Diffusion Policy"
        ]
        
        # Shorter names for plotting
        method_names = {
            "Phys2Real [CoM=0.076, sigma=0.155]": "★ Phys2Real",
            "RMA phase 1 [VLM=0.076]": "RMA Phase 1 (VLM)",
            "RMA phase 1 [privileged=-0.0714]": "RMA Phase 1 (Privileged)",
            "RMA-only [history encoder]": "RMA-only",
            "DR [-0.35, 0.75]": "DR",
            "Diffusion Policy": "Diffusion Policy"
        }
    else:
        # Methods for weight top dataset (order from CSV)
        methods = [
            "Phys2Real [CoM=0.40, sigma=0.14]",
            "RMA phase 1 [VLM=0.40]",
            "RMA phase 1 [privileged=0.6059]",
            "RMA-only [history encoder]",
            "DR [-0.35, 0.75]",
            "Diffusion Policy"
        ]
        
        # Shorter names for plotting
        method_names = {
            "Phys2Real [CoM=0.40, sigma=0.14]": "★ Phys2Real",
            "RMA phase 1 [VLM=0.40]": "RMA Phase 1 (VLM)",
            "RMA phase 1 [privileged=0.6059]": "RMA Phase 1 (Privileged)",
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
    """Create CDF-style step plot with zoomed subplot for <5cm."""
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 14))
    
    # Method-specific color mapping to ensure consistency across plots
    method_colors = {
        "DR": '#1f77b4',  # Blue
        "RMA Phase 1 (Privileged)": '#ff7f0e',  # Orange
        "RMA-only": '#d62728',  # Red
        "Diffusion Policy": '#9467bd',  # Purple (consistent across both plots)
    }
    
    # Phys2Real methods get consistent colors
    if "Weight at Top" in title_suffix:
        method_colors.update({
            "RMA Phase 1 (VLM)": '#ff1493',  # Deep pink for VLM
            "★ Phys2Real": '#2ca02c',  # Green
        })
    else:
        method_colors.update({
            "RMA Phase 1 (VLM)": '#ff1493',  # Deep pink for VLM (consistent)
            "★ Phys2Real": '#2ca02c',  # Green
        })
    
    for i, (method, distances) in enumerate(method_data.items()):
        if not distances:
            continue
            
        # Sort distances for CDF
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
        
        # Count data points >5cm for annotation
        points_over_5cm = np.sum(np.array(distances_sorted) > 5.0)
        
        # Get method-specific color
        method_color = method_colors.get(method, '#000000')  # Default to black if method not found
        
        # Determine line thickness and style - more contrast + colorblind-friendly
        line_width = 8.0 if "★" in method else 5.0
        
        # Line styles - back to simple version
        line_style = ':' if "Privileged" in method else '-'
        
        # Format legend label
        if "★" in method:
            legend_label = f"$\\mathbf{{{method}}}$"
        else:
            legend_label = f"{method}"
        
        # Plot faded step function on left subplot
        ax1.step(x_vals, y_vals, where='post', 
                color=method_color, 
                linestyle=line_style, linewidth=3.5, alpha=0.5)
        
        # Add smooth interpolated curve
        if len(distances_sorted) > 2:
            # Remove duplicates while preserving order
            unique_x = []
            unique_y = []
            for j, dist in enumerate(distances_sorted):
                if j == 0 or dist != unique_x[-1]:
                    unique_x.append(dist)
                    unique_y.append((j + 1) / total_trials)
            
            if len(unique_x) > 2:
                try:
                    f = interp1d(unique_x, unique_y, kind='linear', bounds_error=False, fill_value='extrapolate')
                    x_smooth = np.logspace(np.log10(unique_x[0]), np.log10(unique_x[-1]), 100)
                    y_smooth = f(x_smooth)
                    y_smooth = np.clip(y_smooth, 0, 1)
                    
                    ax1.plot(x_smooth, y_smooth, 
                            label=legend_label, 
                            color=method_color, 
                            linestyle=line_style, linewidth=line_width, alpha=1.0)
                except:
                    # Fallback to step function if interpolation fails
                    ax1.step(x_vals, y_vals, where='post', 
                            label=legend_label, 
                            color=method_color, 
                            linestyle=line_style, linewidth=line_width, alpha=1.0)
            else:
                # Fallback to step function for insufficient unique points
                ax1.step(x_vals, y_vals, where='post', 
                        label=legend_label, 
                        color=method_color, 
                        linestyle=line_style, linewidth=line_width, alpha=1.0)
        else:
            # Fallback to step function for insufficient data
            ax1.step(x_vals, y_vals, where='post', 
                    label=legend_label, 
                    color=method_color, 
                    linestyle=line_style, linewidth=line_width, alpha=1.0)
        
        # Removed scatter points for cleaner look
        
        # Plot zoomed view (<5cm) on right subplot
        # Filter data for <5cm
        x_vals_zoom = [x for x in x_vals if x <= 5.0]
        y_vals_zoom = y_vals[:len(x_vals_zoom)]
        
        # Add the 5cm boundary point if there's data beyond it
        if points_over_5cm > 0:
            # Find the cumulative probability at 5cm
            prob_at_5cm = np.sum(np.array(distances_sorted) <= 5.0) / total_trials
            if x_vals_zoom[-1] < 5.0:
                x_vals_zoom.append(5.0)
                y_vals_zoom.append(prob_at_5cm)
        
        # Plot faded step function on right subplot (no legend - avoid duplication)
        ax2.step(x_vals_zoom, y_vals_zoom, where='post', 
                color=method_color, 
                linestyle=line_style, linewidth=3.5, alpha=0.5)
        
        # Add smooth interpolated curve for zoomed view
        distances_under_5cm = [d for d in distances_sorted if d <= 5.0]
        if len(distances_under_5cm) > 2:
            proportions_under_5cm = [(j + 1) / total_trials for j, d in enumerate(distances_sorted) if d <= 5.0]
            # Remove duplicates for zoomed view too
            unique_x_zoom = []
            unique_y_zoom = []
            for j, dist in enumerate(distances_under_5cm):
                if j == 0 or dist != unique_x_zoom[-1]:
                    unique_x_zoom.append(dist)
                    unique_y_zoom.append(proportions_under_5cm[j])
            
            if len(unique_x_zoom) > 1:
                try:
                    f_zoom = interp1d(unique_x_zoom, unique_y_zoom, kind='linear', bounds_error=False)
                    x_smooth_zoom = np.linspace(min(unique_x_zoom), min(5.0, max(unique_x_zoom)), 100)
                    y_smooth_zoom = f_zoom(x_smooth_zoom)
                    y_smooth_zoom = np.clip(y_smooth_zoom, 0, 1)
                    
                    ax2.plot(x_smooth_zoom, y_smooth_zoom, 
                            color=method_color, 
                            linestyle=line_style, linewidth=line_width, alpha=1.0)
                except:
                    pass  # Just use faded step function if interpolation fails
        
        # Removed scatter points for cleaner look
    
    # Add success threshold lines
    ax1.axvline(x=3.0, color='black', linestyle=':', alpha=1.0, linewidth=4.0, 
                label='Success Threshold (3cm)')
    ax2.axvline(x=3.0, color='black', linestyle=':', alpha=1.0, linewidth=4.0, 
                label='Success Threshold (3cm)')
    
    # Add 5cm boundary line on right subplot
    ax2.axvline(x=5.0, color='red', linestyle='--', alpha=0.8, linewidth=3.5, 
                label='5cm Boundary')
    
    # Styling for left subplot (full range with log scale)
    ax1.set_xlabel('Position Error (cm) - Log Scale', fontsize=24, fontweight='bold')
    ax1.set_ylabel('Cumulative Probability', fontsize=24, fontweight='bold')
    ax1.set_title('Full Range CDF (Log Scale)', fontsize=26, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.4, linestyle='-', linewidth=1.0)
    ax1.grid(True, alpha=0.2, linestyle='-', linewidth=0.5, which='minor')
    # Position legend based on dataset to avoid blocking curves
    legend_loc = 'upper left' if "Weight at Top" in title_suffix else 'lower right'
    ax1.legend(loc=legend_loc, fontsize=22, framealpha=0.95)
    ax1.tick_params(axis='both', which='major', labelsize=20, width=2, length=8)
    ax1.tick_params(axis='both', which='minor', labelsize=18, width=1.5, length=6)
    
    # Set axis limits for full range (log scale)
    min_dist = min([min(d) if d else 1.0 for d in method_data.values() if d])
    max_dist = max([max(d) if d else 0 for d in method_data.values()])
    ax1.set_xlim(min_dist * 0.8, max_dist * 1.2)
    ax1.set_ylim(0, 1.05)
    
    # Styling for right subplot (zoomed <5cm)
    ax2.set_xlabel('Position Error (cm)', fontsize=24, fontweight='bold')
    ax2.set_ylabel('Cumulative Probability', fontsize=24, fontweight='bold')
    ax2.set_title('Zoomed View (≤5cm)', fontsize=26, fontweight='bold')
    ax2.grid(True, alpha=0.4, linestyle='-', linewidth=1.0)
    ax2.tick_params(axis='both', which='major', labelsize=20, width=2, length=8)
    
    # Add legend to second subplot too (same as first)
    handles, labels = ax1.get_legend_handles_labels()
    ax2.legend(handles, labels, loc=legend_loc, fontsize=22, framealpha=0.95)
    
    # Set axis limits for zoomed view
    ax2.set_xlim(-0.2, 5.2)
    ax2.set_ylim(0, 1.05)
    
    # Overall title
    fig.suptitle(f'Position Error CDF{title_suffix}', 
                fontsize=30, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Plot saved to: {output_path}")
    
    plt.show()

def print_summary_stats(method_data):
    """Print summary statistics for each method."""
    print("\nSummary Statistics:")
    print("=" * 60)
    
    for method, distances in method_data.items():
        if not distances:
            print(f"{method}: No data")
            continue
            
        distances = np.array(distances)
        print(f"\n{method}:")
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
            "output": "position_error_cdf_weighttop.png",
            "title": "Weight at Top"
        },
        {
            "path": Path("/home/maggiewang/Workspace/sim-to-real-rl/analysis/tblock/TBLOCK results for icra 2025(TBLOCK_COM - 09-12 weightlessbo).csv"),
            "output": "position_error_cdf_weightbottom.png", 
            "title": "Weight at Bottom"
        }
    ]
    
    for csv_info in csv_files:
        csv_path = csv_info["path"]
        
        if not csv_path.exists():
            print(f"Error: CSV file not found at {csv_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing: {csv_info['title']}")
        print(f"{'='*60}")
        
        # Parse the data
        print("Parsing CSV data...")
        method_data = parse_csv_data(csv_path)
        
        # Print summary statistics
        print_summary_stats(method_data)
        
        # Create the plot
        output_path = csv_path.parent / csv_info["output"]
        create_cdf_plot(method_data, output_path, title_suffix=f" ({csv_info['title']})")

if __name__ == "__main__":
    main()