# SpaceDrive 上复现 OpenDriveVLA 结构化 Token：可行性报告

## 1. 一句话结论

**可行，且建议做「混合增强」而不是全量移植。**

SpaceDrive 与 OpenDriveVLA 都走「外部特征 → 对齐到 LLM 隐空间 → 在特殊占位处写入 `inputs_embeds`」这条路；SpaceDrive 已有图像 PE 叠加、`<POS_*>`、ego feature 等注入先例，工程上可扩展。但不建议用 UniAD 替换 Qwen2.5-VL 视觉塔，否则会丢掉 SpaceDrive 的空间 PE + 坐标回归核心，接近重做一个系统。

---

## 2. 两边各自在做什么

### 2.1 OpenDriveVLA：结构化环境 token

三种视觉 token（论文 `{v_scene, v_agent, v_map}`，代码里 Agent 叫 Track）：

| 类型 | 来源 | 形态 |
|------|------|------|
| Scene | UniAD 多视角 2D 特征 adaptive max pool | 固定约 90 个 token |
| Track / Agent | UniAD 活跃 track query | 变长 `[N_a, 256]` |
| Map | PanSeg thing + stuff query | 变长 `[N_m, 256]` |

经三个独立 MLP projector 映到 Qwen 词嵌入维，在 prompt 的 `<SCENE>/<TRACK>/<MAP>` 处展开注入。Ego / Command / 历史轨迹是**纯文本**，不是视觉 token。轨迹输出也是数字文本。

关键代码参考：

- 编码：`OpenDriveVLA/llava/model/llava_arch.py` → `encode_vision_tower_result`
- 注入：同文件 → `prepare_inputs_labels_for_multimodal_uniad_vlm`
- Prompt：`OpenDriveVLA/drivevla/data_utils/build_llava_conversation.py`
- 论文：[arXiv:2503.23463](https://arxiv.org/abs/2503.23463)

### 2.2 SpaceDrive：空间感知 VLM

- 多视角图走 **Qwen2.5-VL / LLaVA 原生视觉塔**
- UniDepth 估深度 → 反投影到 lidar → **3D PE 加到每个视觉 token**
- 坐标用 `<POS_INDICATOR>/<POS_EMBEDDING>`，MLP 回归轨迹（非逐位数字生成）
- SpaceDrive+ 另有 ego MLP feature + 历史位姿 PE
- **没有**独立 BEV / track / map encoder；agent、地图最多以文本 VQA 出现

关键代码参考：

- 总控：`projects/mmdet3d_plugin/models/vlm/spacedrive.py`
- Embed 融合：`projects/mmdet3d_plugin/models/vlm_utils/custom_qwen.py`（`image_embeds + pos_emb`、`masked_scatter`）
- Prompt / 坐标 token：`projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py` → `LoadAnnoatationVQA`
- 论文：[arXiv:2512.10719](https://arxiv.org/abs/2512.10719)

### 2.3 核心差异

| 维度 | OpenDriveVLA | SpaceDrive 现状 |
|------|--------------|-----------------|
| 三类结构化视觉 token | Scene / Track(Agent) / Map | **无**；无 BEV/track/map encoder |
| 视觉进入 LLM | UniAD query → 3 个 projector → `<SCENE>/<TRACK>/<MAP>` 展开 | Qwen ViT patch → 可选 `+3D PE` → `<\|image_pad\|>` |
| Ego | **纯文本** | Plus：`ego_status_mlp` + 历史 xyz PE |
| 轨迹输出 | 数字文本 `(x,y)` | `<POS_EMBEDDING>` + MLP 回归 |
| 感知依赖 | 强依赖 UniAD track+map | 仅 UniDepth；agent/map 最多文本 VQA |

可以概括为：

- OpenDriveVLA 强在：**谁 / 哪条路**（实例级、地图级可寻址 query）
- SpaceDrive 强在：**在哪 / 差多少**（稠密几何 PE + 坐标回归）

二者正交，适合叠加，不适合互相替代。

---

## 3. 为什么 Hybrid 可行

1. **注入机制同类**  
   OpenDriveVLA：负索引占位 → splice 进 `inputs_embeds`。  
   SpaceDrive：`masked_scatter` 写图像 / POS，以及向 `input_ids` 插入 ego 槽位。  
   在 Qwen 路径上增加 Scene/Track/Map 占位并展开，是同一类扩展。

2. **信息互补**  
   SpaceDrive 缺显式 agent/map 表征；结构化 token 正好补这块。保留视觉 3D PE 与 `<POS_*>`，不牺牲其主创新。

3. **Scene 可弱化**  
   OpenDriveVLA 的 Scene 是 UniAD 2D 特征池化。若保留带 3D PE 的 Qwen 多视角 patch，Scene 高度冗余。落地应 **Track + Map 优先，Scene 做消融**。

4. **可离线验证**  
   OpenDriveVLA 支持预计算 `uniad_pth`（`{sample_token}.pth`）。可先吃离线特征验证「结构化注入是否涨点」，再考虑在线挂 UniAD，避开两套 mmdet3d/mmcv 依赖冲突。

---

## 4. 推荐目标形态

### 4.1 保留

- `vis_3d_pos` / `io_3d_pos`
- `<POS_*>` + MLP 回归
- SpaceDrive+ ego（若用 Plus）
- LoRA + planning-only 训练范式

### 4.2 新增

- 离线（或后续在线）UniAD → Track / Map（可选 Scene）query
- 三个（或两个）MLP projector：`256 → Qwen hidden`（7B 约 3584，不是 OpenDriveVLA 0.5B 的 896）
- Prompt 中增加 Scene/Track/Map 段
- 在 `CustomQwen` 的 `inputs_embeds` 组装处注入；对应 label 为 `IGNORE_INDEX`

### 4.3 不默认做

- 用 UniAD 替换 Qwen ViT
- 把轨迹改回纯数字文本生成

### 4.4 目标数据流（概念）

```text
多视角图像
  ├─→ Qwen2.5-VL Vision + 3D PE  ──┐
  └─→ UniAD Track+Map（冻结/离线）│
        ├─ track_query → projector_track ─┤
        └─ map query   → projector_map   ─┤
                                          ▼
                         CustomQwen inputs_embeds 组装
                         （+ ego feature/PE + command 文本）
                                          ▼
                                    Language Model
                                          ▼
                         POS_EMBEDDING hidden → MLP 轨迹回归
```

---

## 5. 实现时会动到的模块（后续落地参考）

| 层级 | 位置 | 做什么 |
|------|------|--------|
| 词表 / 常量 | `datasets/utils/constants.py`、`tools/token_additor.py` | 占位符与可选 delimiter |
| 数据 Prompt | `LoadAnnoatationVQA`（`transform_3d.py`） | 插入结构化段，与现有 planning / POS 答案兼容 |
| 特征源 | 新 loader | 读 `data/uniad_results_for_vlm/{train\|val}/{sample_token}.pth` |
| Projector | `models/vlm/spacedrive.py` | `mm_projector_track/map/(scene)` |
| 注入 | `models/vlm_utils/custom_qwen.py`（及对称的 llava） | 展开占位并写入 embeds；变长需 pad |
| 训练 | 新 config（建议基于 `spacedrive_plus_qwen.py`） | 冻结 UniAD；训 projector + LoRA + 坐标头；CE + `loss_pos` |

### 5.1 OpenDriveVLA 离线特征约定

- 路径模式：`data/uniad_results_for_vlm/{train|val}/{sample_token}.pth`
- `{sample_token}` = nuScenes sample token（= `img_metas['sample_idx']`）
- VLM 实际消费的 keys：
  - `result_track["track_query_embeddings"]`：`[N, 256]`
  - `result_track["img_feat_2D"]`：`[1, 6, 256, 15, 25]`（Scene 用）
  - `result_seg["chosen_output_query_things"]` + `["output_query_stuff"]`：拼成 Map

说明：当前本机若无现成 UniAD 离线 cache，需从 OpenDriveVLA 远程拉取或自行用 UniAD dump。

---

## 6. 风险与成本

| 风险 | 严重度 | 说明 |
|------|--------|------|
| UniAD / mmdet3d 依赖冲突 | 高 | 两套栈不同；离线特征可先规避 |
| Scene 与 Qwen 视觉冗余 | 中 | 盲目加 Scene 可能不涨点；应用消融 |
| 变长 Track/Map 与 batching | 中 | SpaceDrive 现多为 batch=1，初期可固定 |
| 显存与序列长度 | 中 | 7B + 多视角 patch + 额外数十 query |
| 效果复现 ≠ 指标复刻 | 中 | 基座、输出头、数据配方不同；目标是验证增益，不是对齐 OpenDriveVLA 绝对 L2 |
| 与 3D PE 交互未知 | 低–中 | 可对 track/map 中心再叠 `PositionalEncoding3D`，有研究价值，非必须 |

---

## 7. 可行性分层（按保真度）

1. **机制复现（推荐起点，高可行）**  
   离线 UniAD + Track/Map projector + prompt 注入 + 保留 POS 回归。数周量级可跑通消融。

2. **在线感知混合（中等可行）**  
   冻结 UniAD 接入 `SpaceDrive`；需依赖隔离（子进程 / 独立 env / 特征服务）。

3. **无 UniAD 的「类似结构」（可行，保真度低）**  
   GT box / map polyline 或 depth 伪 agent token——只能验证「结构化段」本身，不是 OpenDriveVLA 感知语义。

4. **全量换成 OpenDriveVLA 视觉塔（低性价比）**  
   技术可行，但放弃 SpaceDrive 主创新，不建议作为第一目标。

---

## 8. 建议验证顺序

1. 离线 UniAD 缓存上，只加 **Track + Map**，看相对 SpaceDrive baseline 的开环 L2 / collision。
2. 消融：无结构 / 仅 Track / 仅 Map / Track+Map / +Scene。
3. 可选：对 query 中心叠 3D PE（结构化语义 × 统一空间 PE）。
4. 确认收益后再做在线 UniAD。

---

## 9. 总评

- **是否可行**：是。
- **能否得到同类效果**：可以得到「显式环境结构化 token 进 VLM」的同类机制与预期增益；绝对指标取决于特征与训练配方。
- **正确姿势**：在 SpaceDrive 上做**结构化环境 token 增强**，而不是改造成第二个 OpenDriveVLA。一个补可寻址性，一个补几何精度。
