import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置中文字体（如果系统有宋体或黑体，否则用英文字体）
plt.rcParams['font.family'] = 'DeJavu Serif'
plt.rcParams['font.size'] = 9

fig, ax = plt.subplots(1, 1, figsize=(12, 14))
ax.set_xlim(0, 10)
ax.set_ylim(0, 16)
ax.axis('off')

# 颜色定义
c_input = '#A9D6E5'     # 浅蓝
c_emb = '#90EE90'       # 浅绿
c_interest = '#FFCC99'  # 浅橙
c_mmoe = '#CC99FF'      # 浅紫
c_output = '#FF9999'    # 浅红
c_white = '#FFFFFF'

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

def draw_line(ax, start, end, color='black', lw=1.2):
    """绘制直线"""
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=lw)

# ===========================
# 输入层 (y ≈ 14-15)
# ===========================
layer1_y = 14.2
h = 0.8
w_user = 2.0; w_item = 2.0; w_seq = 4.2
x_user = 1.2; x_item = x_user + w_user + 0.8; x_seq = x_item + w_item + 0.8

draw_rounded_box(ax, (x_user, layer1_y), w_user, h, c_input, 'user_id', bold=True)
draw_rounded_box(ax, (x_item, layer1_y), w_item, h, c_input, 'item_id\n(候选商品)', bold=True)
draw_rounded_box(ax, (x_seq, layer1_y), w_seq, h, c_input,
                 '历史行为序列 S_u\n[(i₁,c₁,ts₁),...,(i_T,c_T,ts_T)]', fontsize=8, bold=True)

# 特征表示层 (y ≈ 12-13)
layer2_y = 12.3
h_emb = 0.7
w_emb = 2.2; w_semb = 4.2
x_user_emb = x_user; x_item_emb = x_item
# Seq Embed 放在右侧位置
x_seq_emb = x_seq

draw_rounded_box(ax, (x_user_emb, layer2_y), w_emb, h_emb, c_emb, 'User Embedding\n(64 dim)', fontsize=8)
draw_rounded_box(ax, (x_item_emb, layer2_y), w_emb, h_emb, c_emb, 'Item Embedding\n(64 dim)', fontsize=8)
draw_rounded_box(ax, (x_seq_emb, layer2_y), w_semb, h_emb, c_emb,
                 'Seq Embed + Type Embed\n(64 dim)', fontsize=8)

# 输入层 -> 特征表示层
draw_arrow(ax, (x_user + w_user/2, layer1_y), (x_user_emb + w_emb/2, layer2_y + h_emb))
draw_arrow(ax, (x_item + w_item/2, layer1_y), (x_item_emb + w_emb/2, layer2_y + h_emb))
draw_arrow(ax, (x_seq + w_seq/2, layer1_y), (x_seq_emb + w_semb/2, layer2_y + h_emb))

# 兴趣建模层 (y ≈ 9-11)
layer3_y_att = 10.8
h_att = 0.7
w_att = w_semb

# Attention Pooling
draw_rounded_box(ax, (x_seq_emb, layer3_y_att), w_att, h_att, c_interest,
                 'Attention Pooling (+ Time Decay)\nα_t = γ_t·exp(score)/Σ...', fontsize=7)

# Transformer (放在 Attention 下方)
layer3_y_trans = 9.4
h_trans = 1.0
w_trans = 6.0
x_trans = (10 - w_trans) / 2  # 居中
draw_rounded_box(ax, (x_trans, layer3_y_trans), w_trans, h_trans, c_interest,
                 'Transformer Encoder\nMulti-Head Self-Attention → FFN → Add & Norm', fontsize=8)

# 序列表示 -> Attention
draw_arrow(ax, (x_seq_emb + w_semb/2, layer2_y), (x_seq_emb + w_semb/2, layer3_y_att + h_att))
# Attention -> Transformer
draw_arrow(ax, (x_seq_emb + w_semb/2, layer3_y_att), (x_trans + w_trans/2, layer3_y_trans + h_trans))

# 特征表示层的 User/Item Embedding 直接向上连接到后续拼接节点（先跳过）

# 拼接节点 (Concat) y ≈ 8.2
concat_x = 5.0; concat_y = 8.2
concat_r = 0.35
circle = patches.Circle((concat_x, concat_y), concat_r, facecolor='white', edgecolor='black', linewidth=1.5)
ax.add_patch(circle)
ax.text(concat_x, concat_y, 'Concat', ha='center', va='center', fontsize=8, fontweight='bold')

# 从 User Embedding、Item Embedding、Attention、Transformer 画线汇聚到 Concat
# User Emb
draw_line(ax, (x_user_emb + w_emb/2, layer2_y), (x_user_emb + w_emb/2, 7.8))
draw_arrow(ax, (x_user_emb + w_emb/2, 7.8), (concat_x - concat_r, concat_y))
# Item Emb
draw_line(ax, (x_item_emb + w_emb/2, layer2_y), (x_item_emb + w_emb/2, 7.9))
draw_arrow(ax, (x_item_emb + w_emb/2, 7.9), (concat_x - concat_r*0.5, concat_y - concat_r*0.5))
# Attention output (从 Attention 右边引出)
draw_line(ax, (x_seq_emb + w_semb/2 + 2.5, layer3_y_att + h_att/2), (x_seq_emb + w_semb/2 + 2.5, 8.0))
draw_arrow(ax, (x_seq_emb + w_semb/2 + 2.5, 8.0), (concat_x + concat_r, concat_y))
# Transformer output (从 Transformer 中间向上到 Concat)
draw_arrow(ax, (x_trans + w_trans/2, layer3_y_trans), (concat_x, concat_y + concat_r))

# 拼接标注
ax.text(concat_x + 0.8, concat_y + 0.2, '[u_user; e_v; u_att; h_seq]\n(256 dim)', fontsize=7, color='gray')

# 多任务学习层 MMoE (y ≈ 6-7.5)
# 专家网络 (Experts)
layer4_expert_y = 7.0
h_exp = 0.6
w_exp = 1.5
n_experts = 3
x_start_exp = 3.0
exp_gap = 0.2
total_exp_w = n_experts * w_exp + (n_experts-1)*exp_gap
x_first_exp = 5.0 - total_exp_w/2  # 居中
for i in range(n_experts):
    x_i = x_first_exp + i*(w_exp + exp_gap)
    draw_rounded_box(ax, (x_i, layer4_expert_y), w_exp, h_exp, c_mmoe, f'E{i+1}', bold=True, fontsize=10)
# 从 Concat 画线到三个专家（汇聚）
for i in range(n_experts):
    x_i = x_first_exp + i*(w_exp + exp_gap)
    draw_arrow(ax, (concat_x, concat_y - concat_r), (x_i + w_exp/2, layer4_expert_y + h_exp), lw=1.0)

# 门控网络 (Gates)
gate_y = 5.7
h_gate = 0.6
w_gate = 1.8
x_gate_ctr = 2.5; x_gate_cvr = 7.5 - w_gate
draw_rounded_box(ax, (x_gate_ctr, gate_y), w_gate, h_gate, c_mmoe, 'Gate_CTR\nsoftmax(Wx)', fontsize=8)
draw_rounded_box(ax, (x_gate_cvr, gate_y), w_gate, h_gate, c_mmoe, 'Gate_CVR\nsoftmax(Wx)', fontsize=8)

# 从 Concat 到 Gate
draw_line(ax, (concat_x - concat_r*0.7, concat_y), (x_gate_ctr + w_gate*0.3, gate_y + h_gate))
draw_arrow(ax, (x_gate_ctr + w_gate*0.3, gate_y + h_gate), (x_gate_ctr + w_gate*0.7, gate_y + h_gate))
draw_line(ax, (concat_x + concat_r*0.7, concat_y), (x_gate_cvr + w_gate*0.7, gate_y + h_gate))
draw_arrow(ax, (x_gate_cvr + w_gate*0.7, gate_y + h_gate), (x_gate_cvr + w_gate*0.3, gate_y + h_gate))

# 从专家到门控：用复杂线表示加权
# 简化：三个专家输出汇合后分别给两个门控
# 可以画一条水平汇聚线
mid_out_x = x_first_exp + total_exp_w/2
draw_line(ax, (x_first_exp + w_exp/2, layer4_expert_y), (x_first_exp + w_exp/2, layer4_expert_y - 0.1))
draw_line(ax, (x_first_exp + w_exp + exp_gap + w_exp/2, layer4_expert_y), (x_first_exp + w_exp + exp_gap + w_exp/2, layer4_expert_y - 0.1))
draw_line(ax, (x_first_exp + 2*(w_exp+exp_gap) + w_exp/2, layer4_expert_y), (x_first_exp + 2*(w_exp+exp_gap) + w_exp/2, layer4_expert_y - 0.1))
# 汇聚线
draw_line(ax, (x_first_exp + w_exp/2, layer4_expert_y - 0.1), (x_first_exp + 2*(w_exp+exp_gap) + w_exp/2, layer4_expert_y - 0.1))
# 从汇聚线分叉到两个Gate
draw_arrow(ax, (x_gate_ctr + w_gate/2, gate_y + h_gate), (x_gate_ctr + w_gate/2, gate_y), lw=1.0)

# 塔网络 (Towers)
tower_y = 4.5
h_tower = 0.7
w_tower = 1.8
x_tower_ctr = x_gate_ctr; x_tower_cvr = x_gate_cvr
draw_rounded_box(ax, (x_tower_ctr, tower_y), w_tower, h_tower, c_mmoe, 'CTR Tower\n(FC→ReLU→Sigmoid)', fontsize=7)
draw_rounded_box(ax, (x_tower_cvr, tower_y), w_tower, h_tower, c_mmoe, 'CVR Tower\n(FC→ReLU→Sigmoid)', fontsize=7)
draw_arrow(ax, (x_gate_ctr + w_gate/2, gate_y), (x_tower_ctr + w_tower/2, tower_y + h_tower))
draw_arrow(ax, (x_gate_cvr + w_gate/2, gate_y), (x_tower_cvr + w_tower/2, tower_y + h_tower))

# 输出层 (y ≈ 2.8)
output_y = 3.0
h_out = 0.7
w_out = 2.0
x_out_ctr = x_tower_ctr + (w_tower - w_out)/2
x_out_cvr = x_tower_cvr + (w_tower - w_out)/2
draw_rounded_box(ax, (x_out_ctr, output_y), w_out, h_out, c_output, 'ŷ_CTR ∈ (0,1)', bold=True)
draw_rounded_box(ax, (x_out_cvr, output_y), w_out, h_out, c_output, 'ŷ_CVR ∈ (0,1)', bold=True)
draw_arrow(ax, (x_tower_ctr + w_tower/2, tower_y), (x_out_ctr + w_out/2, output_y + h_out))
draw_arrow(ax, (x_tower_cvr + w_tower/2, tower_y), (x_out_cvr + w_out/2, output_y + h_out))

# 添加分层标签 (虚线框)
layers = [
    (1.0, 14.0, 8.0, 1.8, '输入层'),
    (1.0, 12.0, 8.0, 2.0, '特征表示层'),
    (2.0, 9.0, 6.0, 2.8, '兴趣建模层'),
    (1.5, 4.5, 7.0, 3.5, '多任务学习层 (MMoE)'),
    (1.8, 2.8, 6.4, 1.5, '输出层')
]
for (x, y, w, h, label) in layers:
    rect = patches.Rectangle((x, y), w, h, linewidth=1, edgecolor='gray', facecolor='none', linestyle='--')
    ax.add_patch(rect)
    ax.text(x + 0.1, y + h - 0.15, label, fontsize=9, color='gray', va='top')

# 图题
plt.suptitle('图4-1 本文模型整体架构图', fontsize=12, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('fig4-1_architecture.png', dpi=300, bbox_inches='tight')
plt.show()