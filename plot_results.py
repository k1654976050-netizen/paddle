#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成评估结果可视化图表
"""

import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'STSong']
matplotlib.rcParams['axes.unicode_minus'] = False

# 加载结果
with open("E:/深度学习实践课程文档/PaddleNLP/evaluation_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

per_class = results["per_class"]
class_names = list(per_class.keys())
accuracies = [per_class[name]["accuracy"] * 100 for name in class_names]

# 按准确率排序
sorted_pairs = sorted(zip(class_names, accuracies), key=lambda x: x[1], reverse=True)
class_names_sorted = [p[0] for p in sorted_pairs]
accuracies_sorted = [p[1] for p in sorted_pairs]

# 颜色映射：高准确率绿色，低准确率红色
colors = []
for acc in accuracies_sorted:
    if acc >= 90:
        colors.append('#2ecc71')
    elif acc >= 80:
        colors.append('#3498db')
    elif acc >= 70:
        colors.append('#f39c12')
    else:
        colors.append('#e74c3c')

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# ========== 图1：各类别准确率水平条形图 ==========
ax1 = axes[0]
y_pos = np.arange(len(class_names_sorted))
bars = ax1.barh(y_pos, accuracies_sorted, color=colors, height=0.6, edgecolor='white', linewidth=0.5)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(class_names_sorted, fontsize=12)
ax1.invert_yaxis()
ax1.set_xlabel('准确率 (%)', fontsize=12)
ax1.set_title('各类别分类准确率', fontsize=14, fontweight='bold')
ax1.set_xlim(0, 105)
ax1.axvline(x=results["overall"]["accuracy"] * 100, color='#e74c3c', linestyle='--', linewidth=1.5, label=f'整体准确率: {results["overall"]["accuracy"]*100:.2f}%')
ax1.legend(fontsize=10)

# 在条形图上显示数值
for bar, acc in zip(bars, accuracies_sorted):
    ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{acc:.1f}%', va='center', fontsize=10)

# ========== 图2：整体指标饼图 + 信息 ==========
ax2 = axes[1]
overall_acc = results["overall"]["accuracy"] * 100
overall_loss = results["overall"]["loss"]

# 饼图
sizes = [overall_acc, 100 - overall_acc]
colors_pie = ['#2ecc71', '#ecf0f1']
wedges, texts, autotexts = ax2.pie(sizes, colors=colors_pie, autopct='%1.2f%%',
                                     startangle=90, pctdistance=0.75,
                                     wedgeprops=dict(width=0.4, edgecolor='white'))
autotexts[0].set_fontsize(14)
autotexts[0].set_fontweight('bold')
autotexts[0].set_color('#2ecc71')
autotexts[1].set_visible(False)

# 中心文字
ax2.text(0, 0, f'{overall_acc:.2f}%\n准确率', ha='center', va='center', fontsize=16, fontweight='bold', color='#2c3e50')

# 右侧信息
info_text = (
    f"模型: BiLSTM + CNN\n"
    f"数据集: THUCNews\n"
    f"测试样本: {results['test_samples']}\n"
    f"类别数: {results['num_classes']}\n"
    f"准确率: {overall_acc:.2f}%\n"
    f"损失值: {overall_loss:.4f}"
)
ax2.text(1.2, 0.5, info_text, transform=ax2.transAxes, fontsize=11,
         verticalalignment='center', family='SimHei',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#ecf0f1', edgecolor='#bdc3c7'))
ax2.set_title('整体评估结果', fontsize=14, fontweight='bold')

plt.tight_layout()
save_path = "E:/深度学习实践课程文档/PaddleNLP/evaluation_results.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"图表已保存到: {save_path}")
