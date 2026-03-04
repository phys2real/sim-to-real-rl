import pandas as pd
import matplotlib.pyplot as plt
import os


# This is not using vlm input
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250707-130122.csv"

# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250707-125928.csv"

# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250707-125744.csv"
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-141804.csv"

# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-142401.csv"
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-141804.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-154527.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250708-154527.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250723-152008.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250723-153239.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250723-162458.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250723-165114.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250723-175508.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250731-154007.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250731-160105.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250731-161700.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA/07-31/episode_20250731-184526.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA/07-31/episode_20250731-191553.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/TBLOCK_RMA/07-31/episode_20250731-195522.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-104403.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-105209.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-110040.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-110622.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-111326.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-112053.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-174802.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250804-175357.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-181817.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-182237.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-182612.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-182941.csv'  # weight at bottom of t block
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-183302.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-183544.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-184315.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-184553.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-184830.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-193730.csv'


# This is using vlm input
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250704-150510.csv"
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-194325.csv"
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250812-195600.csv"

# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250815-111139.csv"
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250815-111529.csv"
# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250815-111832.csv"

# file_path = "/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-142142.csv"

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-142606.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-150105.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-150636.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-163157.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-163701.csv'

# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-165844.csv'
# file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-165807.csv'
file_path = '/home/maggiewang/Workspace/sim-to-real-rl/real_world_logs/episode_20250816-163701.csv'

df = pd.read_csv(file_path)

# Filter to only include rows where episode_time <= 39
# df = df[df["episode_time"] <= 55]

# z columns
z_columns = [f"z_{i}" for i in range(1, 2)]

# Plot
plt.figure(figsize=(12, 6))
for col in z_columns:
    plt.plot(df["episode_time"], df[col], label=col)
    plt.scatter(df["episode_time"], df[col], s=10)

plt.xlabel("Episode Time")
plt.ylabel("z values")
# plt.title("Latent Vector z Over Time (cutoff at 55s)")
plt.title("Latent Vector z Over Time")
# plt.suptitle(os.path.basename(file_path), fontsize=10)
plt.suptitle(os.path.basename(file_path), fontsize=10, x=0.425)

# Move legend outside the plot (right side)
plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
plt.grid(True)
# plt.ylim([0.3, 1.5])
plt.tight_layout(rect=[0, 0, 0.85, 1])  # Adjust layout to make space for legend

# Save figure
filename_base = os.path.splitext(os.path.basename(file_path))[0]
plt.savefig(f"{filename_base}_z_plot.png", dpi=300, bbox_inches="tight")

# Show plot
plt.show()