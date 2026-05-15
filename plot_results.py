import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv('runs/train/.../results.csv')
plt.plot(df['epoch'], df['metrics/mAP50(B)']); plt.savefig('map_curve.png')
# 美化后用于论文