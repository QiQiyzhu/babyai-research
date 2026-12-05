# main-v2 快速入口

本分支基于队友原始 ZIP 的独立副本。原始文件 47 个均逐字节检查未修改。

- `reports/main-v2-offline/RESULTS_ZH.md`：114 组实际离线训练结果、均值和标准差、消融、限制。
- `reports/main-v2-offline/audit.json`：机器可读核验结果；114/114 checkpoint 已重新加载计算准确率。
- `v2/README.md`：环境安装、训练命令、严格划分、S6N3/S7N4/S8N6、GoToSequence 和双语言通路测试命令。
- `runs/main-v2-*/records/`：训练曲线、seed、模型选择、实际更新次数、原始数据血缘记录。
- `runs/main-v2-*/checkpoints/`：新训练权重。

当前只能报告离线专家动作预测准确率，不能报告新的闭环成功率。新增专家示范 0；原始历史预算披露保留。请先在实际 MiniGrid 环境运行增强回放和严格划分验证，再执行正式评估。队友仓库未被修改。
