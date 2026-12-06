# BabyAI main-v4：跨模态融合与严格几何泛化

这是完成 V3 后的独立增量包。所有 V1/V2/V3 文件、数据、权重与结果均保留。V4 不采集任何新专家轨迹。仍须披露历史 pilot/探测的专家预算口径，并确认课程对辅助定位、时序记忆及增强的许可。正式课程主比较保留 Concat vs FiLM，Attention 是同一融合方向的受控替代；严格泛化联合模型是独立扩展。

## 运行

在已经完成 V3 的服务器同一目录执行（不需要再安装依赖）：

```bash
cd /root/projects/babyai-live/babyai-real-experiments
ZIP=/root/babyai-main-v4-overlay.zip
[ -f "$ZIP" ] || ZIP=/babyai-main-v4-overlay.zip
unzip -o "$ZIP" -d . && { nohup bash run_v4.sh core > v4-cloud.log 2>&1 & }
tail -n 40 -f v4-cloud.log
```

`core` 是推荐的正式运行；它包含 99 次正式训练。若希望 Attention 也完成五档曲线，可在第一次启动时把 `core` 改为 `full`（135 次正式训练）。不要同时启动两种模式；`full` 是独立 run，不会复用 `core` 的 checkpoint。另有 `smoke` 仅进行小规模集成检查，不是正式结果。默认四个 CPU worker；可用 `BABYAI_WORKERS=2` 降低内存压力。`flock` 防止 V4 同时写入。按 Ctrl+C 可退出 tail 而不停止 nohup。

运行过程检查：

```bash
cat runs/v4-core/status.json
tail -n 40 v4-cloud.log
```

完整结束后（若用 full，将 core 替换成 full）：

```bash
cp v4-core-results.zip /root/
ls -lh /root/v4-core-results.zip
```

通过 Workbench 下载结果 ZIP 并上传。结果包包含每次训练、模型哈希、验证/专家测试指标、逐回合记录、聚合表、冻结数据清单和代码；checkpoint 单独保存在 `runs/v4-core/train/checkpoints/`（冒烟模型在 `smoke/train/checkpoints/`）。请不要删除它们。相同 profile/代码/数据/runtime 可断点续跑；若修改代码或冻结设置，使用新的输出目录，不允许混用。

## 研究 A：参数量匹配的 Fusion 对照

原始 CNN 结构、平均 32d 词嵌入、方向 one-hot、64d 视觉投影、128 隐藏单元、7 动作输出保持不变。

- Concat：129,031 parameters。
- FiLM：133,255 parameters，conv2/conv3 语言仿射调制。
- Spatial Attention：133,255 parameters，每个对应位置使用语言 query（32->32）和视觉 1x1 key（32->32），对 49 个位置做缩放点积 softmax。使用 `h * (0.5 + 0.5*49*a)` 残差空间门控，保留障碍信息和后续 flatten 空间顺序。每层增加 2,112 参数，两层与 FiLM 精确匹配。Attention 不与 FiLM 叠加。

每种模型均有无增强/联合增强两组；core 为 20/50/100%，full 为 20/35/50/65/100%，每组 seeds 0,1,2。相同冻结原始 split、嵌套数据、公共层显式共享初始权重、相同 batch 顺序、独立的增强 RNG。Adam .002，batch 64，最多 30 epochs，patience 5，**只根据 val action accuracy 选 checkpoint**；记录真实训练更新次数。所有正式模型在冻结的全新 seed 范围上测试 S6N3、S7N4、S8N6 各 300 回合。注意 raw/aug 使用同样每轮样本数量，早停轮数可能不同。注意力热力图记录每个 Attention 模型 S6N3 固定的前 24 个初始观测，含目标/干扰物质量、峰值、两个 7x7 权重图和成功标记；可诊断但不代表因果解释。

## 研究 B：严格几何隔离下的 Grounding + GRU

复用 V3 实际完成的冻结分组（2,746 train、500 val、300 labeled expert test、1,454 parked）。不重新分配、不重新采集；每个比例的原始轨迹数为 549/1373/2746。每个配置使用一致的空间保留型目标组合重映射及联合增强，禁止红钥匙、绿箱、黄球成为训练目标，包括所有增强生成的目标。只允许这些组合以干扰物存在。V3 的几何哈希是 D4（旋转/反射）等价的完整物体占据位置与起点/朝向分组，不是所有局部观测绝对唯一。复核 V3 官方回放审计和 split hash 后才开始训练。

5 arms × 3 fractions × 3 seeds = 45 正式训练：

1. FiLM + Aug
2. FiLM + Aug + Grounding
3. FiLM + Aug + GRU
4. FiLM + Aug + Grounding + GRU
5. FiLM + Aug + Grounding + GRU, 每步清空记忆（同参数量，独立重训，不是在测试时破坏已训练的记忆策略）。

辅助损失使用当前局部观察中与指令匹配的格子（不可见则 none 类，多目标匹配用归一化标签）；辅助权重 .2。策略不接收真值目标位置。GRU 使用当前回合过去的观测前缀，隐藏状态按回合重置；没有未来信息。训练流程复用 V3 causal prefix batch 及只按 val 动作准确率早停。各模型在相同测试上评估：

- 冻结的新随机 seed S6N3/S7N4/S8N6：各 300 回合，属于普通 seed 独立测试，**不声称严格几何隔离**。
- V3 冻结的 300 个严格 OOD 场景与同图 seen-target 目标：各 300 回合。用于直接匹配 V3 研究的定义与地图。
- 可行时额外生成 300 个独立新 seed 的严格 OOD 场景，三个留出目标各 100，几何组与完整严格训练、验证、专家测试集零交集，优先选择未被 V3 OOD 测试使用的几何组。若与 V3 OOD 有几何重叠，会在 `cases.json` 明确计数，不能称为全新几何级重复。若在冻结扫描预算内不足 300 个满足条件的几何组，不放松限制、不伪造结果；只保留原 V3 严格 300 地图，记录 `INFEASIBLE_WITH_SCAN`。所有筛选只看地图和指令，不看模型成绩，在训练前冻结。

## 验证范围

已用本地真实冻结 NPZ 数据完成 6 组 2-epoch smoke；检查了 Attention 参数匹配、公共初始权重、梯度及归一化、FiLM 行为兼容、GRU 因果前缀及 reset-memory、严格 split 数据组隔离、checkpoint reload。附 `v4/local_validation.json`。这些检查不是正式模拟器结果。运行脚本先在官方 MiniGrid 3.3.0 + Gymnasium 1.4.0 上做 smoke，再冻结新测试场景并正式训练。正式测试必须读真实服务器日志及结果包。严格隔离下的模型成绩和 Attention 的收益尚未知，不可预填。
