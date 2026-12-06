# 阿里云真实 BabyAI 实验启动包

## 已完成与待完成

原始 main-v1 文件、5,000 个正式专家回合、main-v2 114 个离线训练 checkpoint 与记录均保留。114 个 checkpoint 的 SHA-256 已重新核对。新增启动器、批量评估和混合控制器已通过 Python/ Bash 语法检查与离线任务清单校验；**本地缺少 Gymnasium/MiniGrid，尚未运行任何新增真实闭环实验**。本包不包含不完整的源码恢复或模拟器替代实现。服务器只允许使用安装的官方 Gymnasium 1.4.0、MiniGrid 3.3.0。

## 快速启动

将 `babyai-real-experiments.zip` 上传到服务器 `/root/`，在 Alibaba Cloud ECS 终端执行：

```bash
mkdir -p /root/projects/babyai-live
unzip -o /root/babyai-real-experiments.zip -d /root/projects/babyai-live
cd /root/projects/babyai-live/babyai-real-experiments
bash run_real_experiments.sh smoke
```

启动器优先检测原有 `/root/projects/babyai/.venv/bin/python`，不修改旧环境。如果没有匹配版本的环境，创建独立 `.venv-live`，安装 CPU PyTorch 和固定的官方模拟器版本。若 PyTorch 下载失败，可在已有 venv 中安装官方依赖，再通过 `BABYAI_PYTHON=/绝对路径/python` 指定它。若提示 venv 缺失，按终端提示安装 python3-venv。不要发送 SSH 密码或私钥。

小规模集成测试后，执行全部实验：

```bash
cd /root/projects/babyai-live/babyai-real-experiments
nohup bash run_real_experiments.sh full > cloud-live.log 2>&1 &
tail -n 80 -f cloud-live.log
```

Ctrl+C 退出 tail 不会停止 nohup 实验。不要同时启动多个写同一结果目录的进程。默认四个 CPU worker；如果内存不足，设置 `BABYAI_WORKERS=2`。如需优先获得 60 个主实验模型的 S6N3/S7N4/S8N6 结果，用 `bash run_real_experiments.sh core`；其输出与 full 单独保存。每个完成的 checkpoint-任务保存逐回合 JSONL、哈希和独立 summary。相同目录、版本、代码、case plan 和输入哈希不变时可重新运行，复用已完成且哈希核对一致的任务。中断的任务重新运行，不覆盖原始 main-v1/main-v2 训练结果。

## 计划规模（尚非结果）

| 模式 | 每任务地图数 | 计划 job 数 | 计划模型 rollout 数 |
|---|---:|---:|---:|
| smoke | 12 | 66 | 1,296 |
| core | 300 | 180 | 54,000 |
| full | 300 | 690 | 282,600 |

这些上限假定所有 checkpoint 的增强回放都通过。Full 包括 114 个 checkpoint 在三种标准环境上的 102,600 次闭环评估，以及空间因素分离、独立新 seed、留出组合、AB/BA/ABC 顺序导航、同图目标交换、FiLM 双语言通路、脱困与混合操作任务。各 job 实际完成数、失败原因及阻塞模型均会记录。先优先调度课程标准主实验，再调度扩展。增强回放不消耗新增专家示范。Smoke 只是集成检查，不作为三种子正式结果。历史 pilot/recon 预算披露仍有效。

## 结果文件

- `runs/live-full/status.json`：完成、失败、被阻塞的 job 数以及实际完成的回合数。
- `runs/live-full/replay_audit.json`：真实模拟器的原始、空间、颜色、类型、语义、联合增强及强制重标记回放检查。原始观察或动作结果不匹配则停止。每类增强审计最多记录前 20 个错误，不伪造通过结果。
- `runs/live-full/cases.json` / `plan.json`：预先冻结的环境种子和任务定义。
- `runs/live-full/aggregate.csv` / `aggregate.json`：按模型、数据档位、任务、环境和干预聚合的三种子统计；同时保留逐种子指标。
- `runs/live-full/jobs/*/episodes.jsonl` / `summary.json`：每个实际闭环回合与汇总。
- `runs/live-full/failures.json`：有异常时记录栈信息。
- `live-full-results.zip`：正常结束或部分失败退出时打包已完成的结果，传回 ChatGPT 即可分析。

## 严格几何划分单独执行

现有 114 个权重来自原始 seed 划分（留出语义实验使用已见组合的 406 个验证回合），不能声称已经实现所有几何不重复。Full 的 300 个平衡留出组合测试只保证未见 seed 和未见目标指令；记录真实 D4 几何重叠，不默认为严格几何分离。新的连续任务也是独立 seed 的探索评估。

如需你们讨论的更严格 D4 几何分离、500 个几何组隔离的 val、4200 个训练场景保留型语义重标记及 300 个独立几何 OOD，单独执行：

```bash
nohup bash run_real_experiments.sh geometry > cloud-geometry.log 2>&1 &
tail -n 80 -f cloud-geometry.log
```

它将尝试构造严格划分、重新回放并训练。小房间的几何组合是有限的：如果实际找不到足量独立几何或准确的500/4200分配，该阶段会停止，不能放松标准后冒称成功。Full 的闭环实验不依赖这个可行性条件。Geometry 模式属于额外训练，保留原始专家预算，不能在原协议与新协议之间直接混合比较。

## 多动作任务与局限

`v2/hybrid.py` 在真实 MiniGrid 上实现探索性混合控制：同房间 Pickup 和 PickupThenGo 使用原版 verifier 设置新任务；PutNext 使用官方 `BabyAI-PutNextLocalS6N4-v0`；Unlock 使用官方 `BabyAI-UnlockLocalDist-v0`。拾取、放置、开门和局部 BFS/探索来自明确的规则，不是 FiLM 从 GoTo 示范学习到的操作技能。控制只读取部分观测、任务文本和自身历史；导航只选择三个已学习的动作，携带物体的格子会显式遮蔽；独立环境 verifier 和奖励决定是否成功。以上新增实现尚未经真实环境集成验证，任何错误都必须记录，不能将语法检查当作实际结果。顺序任务是规则分解和已学技能组合，不是端到端复杂语法学习。正式课程的唯一主要比较仍为 Concat vs FiLM；增强和新任务的预算/课程范围需向老师确认。未修改任何远程 GitHub 仓库。
