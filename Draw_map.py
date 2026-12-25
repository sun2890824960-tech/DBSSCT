import os
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'

categories = ['[1, 3, 5]', '[3, 5, 7]', '[5, 7, 9]', '[7, 9, 11]']
ip_oa = [87.99, 90.49, 88.85, 88.76]
sa_oa = [96.29, 96.74, 96.31, 96.09]
ksc_oa = [97.07, 97.84, 97.26, 97.11]
flt_oa = [96.52, 96.95, 96.74, 96.26]

# categories = ['13×13', '15×15', '16×16', '18×18', '20×20']
# ip_oa = [88.57, 89.44, 90.49, 89.49, 89.45]
# sa_oa = [95.25, 95.66, 95.91, 96.74, 96.29]
# ksc_oa = [96.26, 97.24, 97.31, 97.84, 96.99]
# flt_oa = [96.66, 96.95, 96.12, 95.91, 95.84]

# categories = ['20', '30', '40', '50', '60', '70', '80']
# ip_oa = [89.32, 89.53, 89.7, 89.82, 90.00, 90.49, 90.33]
# sa_oa = [96.41, 96.74, 96.48, 96.24, 96.48, 96.28, 95.86]
# ksc_oa = [97.12, 97.84, 97.55, 97.49, 97.8, 97.81, 97.75]
# flt_oa = [96.49, 96.95, 96.76, 96.5, 96.53, 96.36, 96.34]


bar_width = 0.2

r1 = np.arange(len(categories))
r2 = r1 + bar_width
r3 = r2 + bar_width
r4 = r3 + bar_width


ip_oa_color = '#354E97'
sa_oa_color = '#70A3C4'
ksc_oa_color = '#DF5B3F'
flt_oa_color = '#F5B46F'


plt.bar(r1, ip_oa, width=bar_width, label='IP_OA', color=ip_oa_color, alpha=0.7, linewidth=0.8)
plt.bar(r2, sa_oa, width=bar_width, label='SA_OA', color=sa_oa_color, alpha=0.7, linewidth=0.8)
plt.bar(r3, ksc_oa, width=bar_width, label='KSC_OA', color=ksc_oa_color, alpha=0.7, linewidth=0.8)
plt.bar(r4, flt_oa, width=bar_width, label='FLT_OA', color=flt_oa_color, alpha=0.7, linewidth=0.8)


plt.xticks(r2, categories)


plt.xlabel('Channel groups', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy', fontsize=14, fontweight='bold')


plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1), ncol=4, fontsize=12, frameon=False)


y_ticks = [84, 86, 88, 90, 92, 94, 96, 98, 100]
plt.yticks(y_ticks)
plt.ylim(min(y_ticks), max(y_ticks))


plt.tight_layout()

save_folder = r'D:'

save_path = os.path.join(save_folder, 'Channel_group.png')
plt.savefig(save_path, dpi=300)

plt.show()
