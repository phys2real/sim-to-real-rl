import pandas as pd
import matplotlib.pyplot as plt
import os


# This is not using vlm input
file_path = '/home/maggiewang/Workspace/IsaacLab/logs/rl_games/xarm_push_ik_rel_rma1/2025-07-07_17-09-58/eval_z_encodings.csv'

df = pd.read_csv(file_path)

# Filter to only include rows where episode_time <= 39
df = df[(df["step"] > 200) & (df["step"] <= 300)]

friction_0 = df["physical_property_0"].iloc[5]
friction_1 = df["physical_property_1"].iloc[5]

# z columns
z_columns = [f"z_pred_{i}" for i in range(0, 4)]

# Plot
plt.figure(figsize=(12, 6))
for col in z_columns:
    plt.plot(df["step"], df[col], label=col)
    plt.scatter(df["step"], df[col], s=10)

# Add friction values to legend as dummy (invisible) lines
plt.plot([], [], ' ', label=f"friction_0 = {friction_0:.3f}")
plt.plot([], [], ' ', label=f"friction_1 = {friction_1:.3f}")

plt.xlabel("Step")
plt.ylabel("z values")
plt.title("Latent Vector z Over Episode Steps")
# plt.suptitle(os.path.basename(file_path), fontsize=10)
plt.suptitle(os.path.basename(file_path), fontsize=10, x=0.425)

# Move legend outside the plot (right side)
plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
plt.grid(True)
plt.tight_layout(rect=[0, 0, 0.85, 1])  # Adjust layout to make space for legend

# Save figure
filename_base = os.path.splitext(os.path.basename(file_path))[0]
plt.savefig(f"{filename_base}_z_plot.png", dpi=300, bbox_inches="tight")

# Show plot
plt.show()