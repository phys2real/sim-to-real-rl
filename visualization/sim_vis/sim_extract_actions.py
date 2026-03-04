import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker


# ------------------- Load Data ------------------- #
# file_path = '/home/maggiewang/Workspace/IsaacLab/logs/rl_games/xarm_push_ik_rel_rma_onefrictionval/2025-07-16_14-33-24/eval_z_encodings_0.5_original.csv'
file_path = '/home/maggiewang/Workspace/isaaclab-phys2real/logs/rl_games/xarm_push_ik_rel_newisaaclab_com4/2025-08-15_22-29-23/eval_z_encodings.csv'
df = pd.read_csv(file_path)

# Filter to only include rows where episode_time <= 39
lower_step = 2
upper_step = 100
df = df[(df["step"] > lower_step) & (df["step"] < upper_step)]

obj_x, obj_y = df['obs_curr_0'].values, df['obs_curr_1'].values
ee_x, ee_y = df['obs_curr_16'].values, df['obs_curr_17'].values
target_x, target_y = df['obs_curr_7'].iloc[0], df['obs_curr_8'].iloc[0]
action_x, action_y = df['obs_curr_14'].values, df['obs_curr_15'].values

# episode_time = df['step'].values
# # Shift episode time by lower_step
# episode_time = episode_time - lower_step

episode_time_raw = df['step'].values
episode_time = episode_time_raw - lower_step

# Apply gamma correction
gamma = 0.3  # Try 0.3 if you want even stronger early-step contrast
episode_time_gamma = (episode_time / episode_time.max()) ** gamma

end_rot = 2 * np.arctan2(df['obs_curr_6'].iloc[-1], df['obs_curr_3'].iloc[-1])
# ee_path_length = compute_ee_path_length(df)
friction = df['physical_property_0'].iloc[-1]

# Save actions to new CSV file
df['action_x'] = df['obs_curr_14']
df['action_y'] = df['obs_curr_15']

output_dir = os.path.dirname(file_path)
output_file = os.path.join(output_dir, 'actions_0.5_original.csv')
df[['step', 'action_x', 'action_y']].to_csv(output_file, index=False)