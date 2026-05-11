import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# 设置字体
plt.rcParams['font.family'] = 'DeJavu Serif'
plt.rcParams['font.size'] = 9

fig, ax = plt.subplots(1, 1, figsize=(10, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# 颜色定义
c_input = '#E8E8E8'       # 浅灰
c_expert = '#CC99FF'      # 浅紫（专家网络）
c_gate = '#FFCC99'        # 浅橙（门控网络）
c_tower = '#FF9999'       # 浅红（塔网络）
c_output = '#FF6666'      # 红色（输出）

def draw_rounded_box(ax, xy, width, height, color, text='', fontsize=9, bold=False, text_color='black'):
    """绘制圆角矩形并添加文字"""
    box = FancyBboxPatch(xy, width, height,
                         boxstyle="round,pad=0.1",
                         facecolor=color, edgecolor='black', linewidth=1)
    ax.add_patch(box)
    if text:
        weight = 'bold' if bold else 'normal'
        ax.text(xy[0] + width/2, xy[1] + height/2, text,
                ha='center', va='center', fontsize=fontsize,
                fontweight=weight, color=text_color)

def draw_arrow(ax, start, end, color='black', lw=1.2):
    """绘制连接箭头"""
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color=color, lw=lw))

def draw_line(ax, start, end, color='black', lw=1.0):
    """绘制直线"""
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=lw)

# ===========================
# 输入特征 x (底部居中)
# ===========================
input_x, input_y = 4.0, 0.5
input_w, input_h = 2.0, 0.6
draw_rounded_box(ax, (input_x, input_y), input_w, input_h, c_input,
                 'Input Feature x\n(256 dim)', fontsize=8, bold=True)

# ===========================
# 专家网络 (Expert Networks) - 中间一排
# ===========================
expert_y = 2.5
exp_w, exp_h = 1.5, 0.8
n_experts = 3
exp_gap = 0.3
total_exp_w = n_experts * exp_w + (n_experts - 1) * exp_gap
x_first = 5.0 - total_exp_w / 2

for i in range(n_experts):
    xi = x_first + i * (exp_w + exp_gap)
    draw_rounded_box(ax, (xi, expert_y), exp_w, exp_h, c_expert,
                     f'Expert {i+1}\n(FC→ReLU→FC)', fontsize=8, bold=True)

# 从输入 x 画箭头指向各专家
for i in range(n_experts):
    xi = x_first + i * (exp_w + exp_gap)
    draw_arrow(ax, (input_x + input_w/2, input_y + input_h),
               (xi + exp_w/2, expert_y))

# ===========================
# 门控网络 (Gate Networks) - 左右各一个
# ===========================
gate_y = 4.5
gate_w, gate_h = 2.0, 0.7

# Gate_CTR (左)
gate_ctr_x = 1.5
draw_rounded_box(ax, (gate_ctr_x, gate_y), gate_w, gate_h, c_gate,
                 'Gate_CTR\nsoftmax(W_CTR · x)', fontsize=8, bold=True)

# Gate_CVR (右)
gate_cvr_x = 6.5
draw_rounded_box(ax, (gate_cvr_x, gate_y), gate_w, gate_h, c_gate,
                 'Gate_CVR\nsoftmax(W_CVR · x)', fontsize=8, bold=True)

# 从输入 x 画箭头指向各门控
draw_line(ax, (input_x + input_w/2, input_y + input_h),
          (input_x + input_w/2, gate_y + gate_h - 0.1))
draw_arrow(ax, (input_x + input_w/2, gate_y + gate_h - 0.1),
           (gate_ctr_x + gate_w/2, gate_y + gate_h))
draw_arrow(ax, (input_x + input_w/2, gate_y + gate_h - 0.1),
           (gate_cvr_x + gate_w/2, gate_y + gate_h))

# ===========================
# 专家输出加权 (从专家到门控之间的虚线汇合)
# ===========================
# 三个专家的输出汇合后分别乘以门控权重
merge_y = 6.2

# 画三个专家向上的箭头到一个水平汇合线
for i in range(n_experts):
    xi = x_first + i * (exp_w + exp_gap)
    draw_line(ax, (xi + exp_w/2, expert_y + exp_h), (xi + exp_w/2, merge_y))
# 水平汇合线
draw_line(ax, (x_first + exp_w/2, merge_y),
          (x_first + 2*(exp_w+exp_gap) + exp_w/2, merge_y))

# 从汇合线分叉到两个门控的输出（表示加权求和）
# CTR侧
f_ctr_x = gate_ctr_x + gate_w/2 - 0.6
f_ctr_y = 7.2
draw_arrow(ax, (x_first + exp_w/2 + 0.5, merge_y), (f_ctr_x, f_ctr_y))
# CVR侧
f_cvr_x = gate_cvr_x + gate_w/2 + 0.6
f_cvr_y = 7.2
draw_arrow(ax, (x_first + 2*(exp_w+exp_gap) + exp_w/2 - 0.5, merge_y), (f_cvr_x, f_cvr_y))

# 在汇合处标注公式
ax.text(5.0, 6.6, 'f_k(x) = Σ g_{k,i}(x) · E_i(x)', fontsize=9, ha='center',
        color='gray', fontstyle='italic')

# 塔网络 (Tower Networks)
tower_y = 7.5
tower_w, tower_h = 2.0, 0.7
draw_rounded_box(ax, (gate_ctr_x, tower_y), tower_w, tower_h, c_tower,
                 'CTR Tower\n(FC→Sigmoid)', fontsize=8, bold=True)
draw_rounded_box(ax, (gate_cvr_x, tower_y), tower_w, tower_h, c_tower,
                 'CVR Tower\n(FC→Sigmoid)', fontsize=8, bold=True)

# 从 f_k 到 Tower
draw_arrow(ax, (f_ctr_x, f_ctr_y), (gate_ctr_x + tower_w/2, tower_y))
draw_arrow(ax, (f_cvr_x, f_cvr_y), (gate_cvr_x + tower_w/2, tower_y))

# 输出层
output_y = 8.8
out_w, out_h = 1.8, 0.6
draw_rounded_box(ax, (gate_ctr_x + tower_w/2 - out_w/2, output_y), out_w, out_h, c_output,
                 'ŷ_CTR', bold=True, fontsize=11)
draw_rounded_box(ax, (gate_cvr_x + tower_w/2 - out_w/2, output_y), out_w, out_h, c_output,
                 'ŷ_CVR', bold=True, fontsize=11)

draw_arrow(ax, (gate_ctr_x + tower_w/2, tower_y + tower_h),
           (gate_ctr_x + tower_w/2, output_y + out_h))
draw_arrow(ax, (gate_cvr_x + tower_w/2, tower_y + tower_h),
           (gate_cvr_x + tower_w/2, output_y + out_h))

# ===========================
# 分层虚线框
# ===========================
layers = [
    (0.5, 0.0, 9.0, 1.6, 'Input'),
    (0.5, 2.0, 9.0, 1.8, 'Expert Networks (Shared)'),
    (0.5, 4.0, 9.0, 1.6, 'Gate Networks (Task-Specific)'),
    (0.5, 6.2, 9.0, 2.3, 'Weighted Sum & Tower'),
    (0.5, 8.5, 9.0, 1.2, 'Output'),
]
for (x, y, w, h, label) in layers:
    rect = patches.Rectangle((x, y), w, h, linewidth=1, edgecolor='gray',
                             facecolor='none', linestyle='--')
    ax.add_patch(rect)
    ax.text(x + 0.1, y + h - 0.15, label, fontsize=8, color='gray', va='top')

plt.suptitle('图4-2 MMoE多任务学习结构示意图', fontsize=12, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('fig4-2_mmoe.png', dpi=300, bbox_inches='tight')
plt.show()