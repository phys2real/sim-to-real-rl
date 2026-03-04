#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Set font to PT Sans for consistency with other figures
import matplotlib.font_manager as fm
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS55F.ttf')  # Regular
fm.fontManager.addfont('/home/maggiewang/.fonts/PTS75F.ttf')  # Bold
plt.rcParams['font.family'] = 'PT Sans'

def parse_hammer_csv(csv_path):
    """Parse hammer CSV data and extract time information for each method."""
    
    # Read CSV file
    try:
        df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return {}
    
    # Dictionary to store time data for each method
    method_times = {}
    
    # Methods to look for based on the hammer CSV format
    methods = [
        "DR [-0.13, 0.13]",
        "Phys2Real [CoM=0.89, sigma=0.12]"
    ]
    
    # Shorter names for plotting
    method_names = {
        "DR [-0.13, 0.13]": "DR",
        "Phys2Real [CoM=0.89, sigma=0.12]": "Phys2Real"
    }
    
    # Initialize data storage
    for method in methods:
        method_times[method_names[method]] = []
    
    # Skip summary statistics (rows after "Method" header)
    stop_parsing = False
    
    # Process each row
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
                # Extract time data from columns 7, 11, 15, 19, 23 (Time columns for trials 1-5)
                # Based on CSV: 1: Pos Err,1: Orient Err,1: Time is at columns 5,6,7
                time_cols = [7, 11, 15, 19, 23]
                times = []
                
                for col in time_cols:
                    if col < len(row) and pd.notna(row[col]):
                        try:
                            time_val = float(row[col])
                            if 0 < time_val < 300:  # Valid time range (0 to 300 seconds)
                                times.append(time_val)
                        except (ValueError, TypeError):
                            continue
                
                if times:  # Only add if we have valid time data
                    method_times[method_names[method]].extend(times)
                break
    
    return method_times

def create_box_plot(method_times, output_path=None):
    """Create a publication-ready box plot comparison for DR vs Phys2Real methods."""
    
    if not method_times:
        print("No time data found!")
        return
    
    # Create single plot with publication-ready size 
    fig, ax = plt.subplots(1, 1, figsize=(9, 6))
    
    # Prepare data for box plot
    data = []
    labels = []
    colors = {'DR': '#ff7f0e', 'Phys2Real': '#2ca02c'}
    
    for method, times in method_times.items():
        data.append(times)
        labels.append(method)  # Remove sample size from labels for cleaner look
    
    # Create box plot with publication styling
    bp = ax.boxplot(data, labels=labels, patch_artist=True, 
                   showmeans=False, meanline=False, notch=False,
                   widths=0.4)
    
    # Color the boxes with publication-appropriate styling
    for patch, method in zip(bp['boxes'], method_times.keys()):
        patch.set_facecolor(colors.get(method, '#1f77b4'))
        patch.set_alpha(0.8)
        patch.set_linewidth(3)
    
    # Customize whiskers, caps, and medians with thicker lines
    for whisker in bp['whiskers']:
        whisker.set_color('black')
        whisker.set_linewidth(3)
    
    for cap in bp['caps']:
        cap.set_color('black')
        cap.set_linewidth(3)
    
    for median in bp['medians']:
        median.set_color('darkred')
        median.set_linewidth(4)
    
    # Add individual data points with jitter
    for i, (method, times) in enumerate(method_times.items(), 1):
        x = np.random.normal(i, 0.05, size=len(times))
        ax.scatter(x, times, alpha=0.7, s=60, color='black', 
                  edgecolors=colors.get(method, '#1f77b4'), linewidth=2)
    
    # Publication-ready formatting with larger fonts
    ax.set_ylabel('Completion Time (seconds)', fontsize=24, fontweight='bold')
    ax.set_title('Hammer Task Completion Time', fontsize=30, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='y', linewidth=1)
    ax.tick_params(axis='both', which='major', labelsize=20, width=2, length=6)
    ax.tick_params(axis='x', which='major', labelsize=22, pad=10)
    
    # Make spines thicker
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    
    # Add statistics text box with publication-ready styling
    stats_text = ""
    for method, times in method_times.items():
        mean_time = np.mean(times)
        median_time = np.median(times)
        std_time = np.std(times)
        stats_text += f"{method}:\n"
        stats_text += f"  Mean: {mean_time:.1f}s\n"
        stats_text += f"  Median: {median_time:.1f}s\n"
        stats_text += f"  Std: {std_time:.1f}s\n\n"
    
    # Add statistics text box outside the plot area with publication styling
    fig.text(0.74, 0.5, stats_text, fontsize=16, fontweight='bold',
             verticalalignment='center', horizontalalignment='left',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.9, 
                      edgecolor='black', linewidth=2))
    
    plt.tight_layout()
    plt.subplots_adjust(right=0.70)  # Adjust for more compact figure
    
    # Save plot with high DPI for publication (without bbox_inches='tight' to include external text)
    if output_path:
        plt.savefig(output_path, dpi=300, facecolor='white')
        print(f"Publication-ready box plot saved to: {output_path}")
    
    plt.show()
    return fig

def create_comparison_plot(method_times, output_path=None):
    """Create a comparison plot with both methods overlayed."""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    colors = {'DR': '#ff7f0e', 'Phys2Real': '#2ca02c'}
    
    for method, times in method_times.items():
        color = colors.get(method, '#1f77b4')
        ax.hist(times, bins=8, alpha=0.7, label=f'{method} (n={len(times)})', 
               color=color, edgecolor='white', linewidth=1.5)
        
        # Add mean line
        mean_time = np.mean(times)
        ax.axvline(mean_time, color=color, linestyle='--', linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Completion Time (seconds)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Hammer Task: Completion Time Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    if output_path:
        comparison_path = str(output_path).replace('.png', '_comparison.png')
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {comparison_path}")
    
    plt.show()
    return fig

def print_time_statistics(method_times):
    """Print detailed time statistics for each method."""
    print("\\n" + "="*60)
    print("HAMMER TASK COMPLETION TIME STATISTICS")
    print("="*60)
    
    for method, times in method_times.items():
        if times:
            times_arr = np.array(times)
            print(f"\\n{method}:")
            print(f"  Total Trials: {len(times)}")
            print(f"  Mean Time: {np.mean(times_arr):.1f} seconds")
            print(f"  Median Time: {np.median(times_arr):.1f} seconds")
            print(f"  Std Dev: {np.std(times_arr):.1f} seconds")
            print(f"  Min Time: {np.min(times_arr):.1f} seconds")
            print(f"  Max Time: {np.max(times_arr):.1f} seconds")
            
    # Statistical comparison
    if len(method_times) == 2:
        dr_times = method_times.get('DR', [])
        phys2real_times = method_times.get('Phys2Real', [])
        
        if dr_times and phys2real_times:
            print(f"\\n" + "="*40)
            print("COMPARISON:")
            print("="*40)
            dr_mean = np.mean(dr_times)
            p2r_mean = np.mean(phys2real_times)
            
            if dr_mean < p2r_mean:
                faster_method = "DR"
                time_diff = p2r_mean - dr_mean
            else:
                faster_method = "Phys2Real"
                time_diff = dr_mean - p2r_mean
                
            print(f"{faster_method} is faster by {time_diff:.1f} seconds on average")
            print(f"DR mean: {dr_mean:.1f}s vs Phys2Real mean: {p2r_mean:.1f}s")

def main():
    # Path to hammer CSV file
    csv_path = Path("/home/maggiewang/Workspace/sim-to-real-rl/analysis/hammer/09-13_01_hammer.csv")
    
    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        return
    
    print("Processing hammer completion time data...")
    
    # Parse the CSV data
    method_times = parse_hammer_csv(csv_path)
    
    if not method_times:
        print("No valid time data found in CSV file.")
        return
    
    # Print statistics
    print_time_statistics(method_times)
    
    # Create box plot
    output_path = csv_path.parent / "hammer_completion_time_comparison.png"
    create_box_plot(method_times, output_path)

if __name__ == "__main__":
    main()