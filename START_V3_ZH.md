# BabyAI main-v3：在已完成的真实环境工程上续跑

## 上传、执行
这是增量包，只有新代码。务必解压到**原本已完成282,600次评估的项目根目录**，保留 `.venv-live`、`data/main-v1`、`runs/main-v2-*`、`runs/live-full/replay_audit.json`。不要删除旧结果，不用重新安装 PyTorch。

```bash
cd /root/projects/babyai-live/babyai-real-experiments
unzip -o /root/babyai-main-v3-overlay.zip -d .
ls -l run_followup.sh
nohup bash run_followup.sh full > v3-cloud.log 2>&1 &
tail -n 50 -f v3-cloud.log
```

若上传在 `/` 而不是 `/root/`，请将 ZIP 路径改为 `/babyai-main-v3-overlay.zip`。只有完成后才启动新的流程；同一任务不要重复启动两份。按 Ctrl+C 退出 tail 不会取消后台运行。

## 设计与验收
1. `smoke`：校验旧数据和真实回放哈希；2轮冒烟训练；在原版环境中比较新旧 greedy 评估器，并测试新控制分支。此阶段不计正式结果，失败则停止正式实验。
2. `replay`：从旧结果中冻结五条真实失败日志，重置真实环境、回放完整动作、核对终止和奖励，保存真实地图 PNG、每步状态及模型动作一致性。
3. `geometry`：D4（旋转及反射）完整占据布局+初始姿态分组。冻结原来的300个测试专家几何组；从新种子选择三种未见目标各100个、300种互异几何；验证选500个互异已见目标几何组；其余可用原始轨迹训练，冲突的轨迹停放，不新增专家示范。按有限扫描和确定性低成本组选择启发式尽量保留训练样本，不保证全局最优；不足时明确报告失败，不放宽。四种模型×20/50/100%×3=36次训练；在300个自然随机新种子、迁移环境、严格组合留出、同地图已见组合及连续任务中评估。严格几何结论只适用于指定几何隔离集，普通 fresh/sequence 仍是 seed 隔离。训练中禁止三种留出目标作为指令，允许作为干扰物；原测试专家另行保留。所有训练条件共享重标记数据；`none` 表示不做额外在线增强，仍包含为了留出而必需的确定性重标记。
4. `recovery`：原有12个满数据 checkpoint，在 S6N3/S8N6 的 AB、BA、ABC 上比较 greedy、cycle-top2、随机时机-top2、cycle-random。每模型/环境/顺序使用60个独立开发地图，选择使平均干预次数最接近 cycle 的随机概率（不看成功率），固定上限8；300张新测试地图独立评估。实际次数可能因提前成功而不相等，报告差异，不能宣称严格相等。72组×4×300=86,400测试回合；9个随机概率+cycle，每组60，共43,200开发回合。
5. `aux-memory`：5档数据、4种核心模型（FiLM+Aug，+目标定位，+GRU，+两者）各3个初始化；另有20/50/100%同参数的每步清空GRU状态对照9组。共69次训练。可见目标位置（49格）+不可见类（1类），多目标概率均分；仅由当前可观察的符号化训练图和指令生成标签，L=BC+0.2*定位损失，测试不读取真实目标。GRU使用当前/过去观测前缀；新episode及新子任务清零，禁止未来观测。所有组每epoch监督相同数量的原始动作，batch64、Adam lr0.002、最多30 epochs、patience5、按val动作准确率选模型；GRU计算更高，需要报告参数/训练步数。按原始 seed 分割训练，五档使用相同嵌套子集。新鲜300种子S6N3/S7N4/S8N6及指定AB/ABC连续任务；不声称这些测试几何独立。

## 运行状态、下载
`cat runs/v3-status.json` 逐阶段记录；`tail -n 30 v3-cloud.log` 查看正在做什么。每阶段结束都会生成/更新 `v3-followup-results.zip`，包含代码、实验清单、所有逐回合和训练记录、几何文件、失败图。checkpoint 保存在 `runs/v3-*-train/checkpoints/`，不放入上传结果包以减小体积。只有所有阶段 PASS 才标记 COMPLETE。若某研究阶段失败，之后独立阶段仍尝试运行；真实 smoke 失败则停止。单独重试 `bash run_followup.sh geometry` / `recovery` / `aux-memory` / `replay`，相同计划下按哈希复用已经完成的任务。请不要修改代码后复用同名目录。几何扫描不足可以扩大 `BABYAI_GEOMETRY_SCAN` 后重试；不能把已有 split 的定义偷偷修改。

```bash
cat runs/v3-status.json
cp v3-followup-results.zip /root/
ls -lh /root/v3-followup-results.zip
```

备注：v3 为探索性扩展，课程主比较仍是原 concat vs FiLM。正式预算5000条，所有追加任务不生成专家示范；历史 pilot/recon 超额记录必须披露，数据增强/额外结构或推理改法需要教师认可。本增量包在当前环境完成了离线小规模训练及代码/前缀一致性验证，尚未在真实环境运行v3；必须以服务器返回的数据为准。严格几何划分、恢复、辅助定位和时序记忆均可能出现负结果。
