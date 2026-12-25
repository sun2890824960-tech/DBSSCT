import os
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'

# x = np.array([0.3, 0.6, 0.9, 1.2, 1.5])
x = np.array([1, 2, 3, 4, 5])
# x = np.array([0.4, 0.5, 0.6, 0.7, 0.8])
# x = np.array([2, 4, 6, 8, 10])

# ksc
dbssct = np.array([88.08, 93.72, 95.54, 97.24, 98.02])
mctgcl = np.array([87.78, 93.43, 94.97, 96.86, 97.95])
# gsc_vit = np.array([87.27, 87.28, 86.29, 92.30, 89.39])
clmg = np.array([87.82, 92.77, 93.98, 96.70, 97.43])
mf = np.array([85.43, 92.28, 89.46, 94.71, 96.37])
# ctm = np.array([95.58, 84.89, 94.09, 92.60, 98.58])
ssftt = np.array([85.77, 93.06, 91.72, 96.28, 97.42])
sp = np.array([78.82, 84.94, 87.81, 90.35, 91.44])
sprn = np.array([83.55, 90.86, 90.58, 94.72, 94.75])
rssan = np.array([70.78, 76.65, 83.97, 87.20, 89.52])
a2s2k = np.array([85.53, 91.02, 91.54, 95.88, 96.94])
# sa
# dbssct = np.array([96.74, 98.08, 99.00, 99.19, 99.28])
# mctgcl = np.array([95.20, 97.53, 98.05, 98.49, 99.04])
# # gsc_vit = np.array([85.64, 77.37, 86.06, 84.81, 78.91])
# clmg = np.array([92.82, 95.86, 96.69, 97.14, 98.15])
# mf = np.array([91.43, 93.09, 96.16, 94.94, 97.28])
# # ctm = np.array([87.79, 94.65, 86.86, 93.94, 92.82])
# ssftt = np.array([93.23, 96.45, 97.92, 98.35, 98.73])
# sp = np.array([87.18, 89.53, 91.10, 91.35, 92.37])
# sprn = np.array([88.42, 92.52, 95.53, 95.80, 95.73])
# rssan = np.array([81.47, 83.50, 85.12, 84.36, 86.83])
# a2s2k = np.array([89.18, 92.61, 94.28, 94.25, 92.96])
# ip
# dbssct = np.array([89.53, 96.10, 97.61, 98.26, 98.74])
# mctgcl = np.array([88.35, 93.44, 94.85, 96.42, 96.23])
# # gsc_vit = np.array([82.61, 79.98, 71.69, 72.12, 73.12])
# clmg = np.array([85.50, 96.73, 97.45, 97.85, 98.11])
# mf = np.array([82.22, 94.92, 93.95, 96.15, 96.53])
# # ctm = np.array([88.18, 85.58, 89.39, 95.78, 95.76])
# ssftt = np.array([86.72, 93.77, 96.94, 97.88, 98.41])
# sp = np.array([75.33, 84.85, 88.06, 90.84, 92.42])
# sprn = np.array([84.18, 90.98, 96.91, 93.06, 92.77])
# rssan = np.array([60.06, 69.95, 76.27, 82.25, 84.98])
# a2s2k = np.array([74.96, 92.36, 95.26, 97.50, 95.24])

mctgcl_color = '#E6E6FA'
gsc_vit_color = '#FFB6C1'
clmg_color = '#b5d4be'
mf_color = '#ADD8E6'
ctm_color = '#FF9933'
ssftt_color = '#33FF57'
sp_color = '#3357FF'
sprn_color = '#33FFF6'
rssan_color = '#FFD133'
a2s2k_color = '#A633FF'
dbssct_color = '#FF3333'

plt.plot(x, mctgcl, label='MCTGCL', marker='s', color=mctgcl_color)
# plt.plot(x, gsc_vit, label='GSC-Vit', marker='^', color=gsc_vit_color)
plt.plot(x, clmg, label='CLMG', marker='D', color=clmg_color)
plt.plot(x, mf, label='MF', marker='v', color=mf_color)
# plt.plot(x, ctm, label='CTM', marker='p', color=ctm_color)
plt.plot(x, ssftt, label='SSFTT', marker='*', color=ssftt_color)
plt.plot(x, sp, label='SP', marker='h', color=sp_color)
plt.plot(x, sprn, label='SPRN', marker='H', color=sprn_color)
plt.plot(x, rssan, label='RSSAN', marker='8', color=rssan_color)
plt.plot(x, a2s2k, label='A2S2K', marker='x', color=a2s2k_color)
plt.plot(x, dbssct, label='Proposed', marker='o', color=dbssct_color)



plt.xlabel('The Percentage of Training Samples(%)', fontsize=14, fontweight='bold')
plt.ylabel('Overall Accuracy(%)', fontsize=14, fontweight='bold')


plt.legend(loc='upper center', bbox_to_anchor=(0.8, 0.29), ncol=2, fontsize=8, frameon=True)

plt.xticks(x)


y_ticks = [65, 70, 75, 80, 85, 90, 95, 100]
# y_ticks = [55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
# y_ticks = [80, 85, 90, 95, 100]
plt.yticks(y_ticks)
plt.ylim(min(y_ticks), max(y_ticks))

save_folder = r'D:'

save_path = os.path.join(save_folder, 'HU_Ratio_1.png')
plt.savefig(save_path, dpi=300)


plt.show()
