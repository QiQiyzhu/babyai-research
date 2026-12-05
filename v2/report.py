"""Generate Chinese result brief and plot from independently audited records."""
import json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('reports/main-v2-offline');a=json.loads((out/'audit.json').read_text());rows=a['rows'];d={(r['protocol'],r['model'],r['augmentation'],r['fraction'],r['sampler'],r['identity']):r for r in rows}
    arms=[('concat','none','Concat'),('film','none','FiLM'),('concat','joint','Concat + Aug'),('film','joint','FiLM + Aug')]
    def cell(r,field='test'):
        if r is None:return '未完成'
        x=r[field];return f"{100*x['mean']:.2f}% ± {100*x['sd']:.2f} pp" if x['sd'] is not None else f"{100*x['mean']:.2f}% (n={r['n']})"
    def get(v,g,f,p='id',s='random',i=False):return d.get((p,v,g,f,s,i))
    md=['# BabyAI main-v2：离线训练与下一步实验审阅','',f"**独立记录审计：{a['total']} 组；checkpoint 重新计算验证：{a['recomputed_checkpoint_predictions']} 组。新增专家示范 0。**",'', '重要：以下所有百分比均为冻结专家状态上的动作准确率，不是闭环成功率。原环境依赖缺失，模拟器回放、几何分组、新 OOD、S8N6 与序列任务尚未实际运行。原始主实验及历史预算披露保留。','', '## 完成矩阵','', '| Run | 已完成 | 计划 | 状态 |','|---|---:|---:|---|']
    for x in a['runs']:md.append(f"| {x['run']} | {x['records']} | {x['expected']} | {'完成' if x['complete'] else '部分完成'} |")
    md+=['','## 1. 五档数据效率（独立专家动作准确率，三种子均值 ± 样本标准差）','','| 原始训练比例 | Concat | FiLM | Concat + Aug | FiLM + Aug | FiLM 增强差值 |','|---:|---:|---:|---:|---:|---:|']
    for f in [20,35,50,65,100]:
        rr=[get(v,g,f) for v,g,_ in arms];delta=100*(rr[3]['test']['mean']-rr[1]['test']['mean']) if rr[3] and rr[1] else None;md.append('| '+str(f)+'% | '+' | '.join(cell(x) for x in rr)+' | '+(f'{delta:+.2f} pp' if delta is not None else '—')+' |')
    md+=['','## 2. 20% FiLM 增强消融','','| 增强方法 | 独立专家准确率 | 验证准确率 |','|---|---:|---:|']
    for g in ['none','space','color','type','semantic','joint']:
        r=get('film',g,20);md.append(f'| {g} | {cell(r)} | {cell(r,"val")} |')
    md+=['','## 3. 采样与初始化','','| 条件 | 数据档位 | 独立专家准确率 |','|---|---:|---:|']
    for f in [20,35]:
        for name,g,s,i in [('随机无增强','none','random',False),('多样性无增强','none','diverse',False),('随机联合增强','joint','random',False),('多样性联合增强','joint','diverse',False),('恒等初始化无增强','none','random',True)]:md.append(f'| {name} | {f}% | {cell(get("film",g,f,s=s,i=i))} |')
    md+=['','## 4. 语义留出探索（原始 seed 划分；不是最终几何去重协议）','', '目标留出 red key / green box / yellow ball。仅训练 seed 内 695 个原始留出目标通过完整属性置换转换为允许组合，保留空间来源；早停使用原始验证集的 406 个已见组合。独立专家测试原始 300 条中只有 36 条属于留出组合，因此这是一项小样本离线诊断，不能替代新的300张独立 OOD 地图。','', '| 数据比例 | 模型 | 全部专家动作准确率 | 已见目标动作准确率 | 留出目标动作准确率 |','|---:|---|---:|---:|---:|']
    for f in [20,100]:
        for v,g,name in arms:
            r=get(v,g,f,'preserve');md.append(f'| {f}% | {name} | {cell(r)} | {cell(r,"test_seen")} | {cell(r,"test_holdout")} |')
    md+=['','## 5. 解释与限制','','- 35%/65% 的新增档位显示联合增强 FiLM 的离线收益，但没有证据确定闭环性能交叉点。20% 下空间单独增强可能好于联合增强；不得据测试结果选择超参数。','- 训练 seed 重复只有3次，SD 不代表对全体环境的置信区间；同一测试集合重复使用，不能把转移样本或900次评估当作独立训练重复。','- 与 main-v1 的 GPU 结果不直接合并：本轮 CPU PyTorch 2.10.0、NumPy 2.3.5，公共层显式共享初始化，原模型仅保留同等架构与配置。','- 几何分组定义为初始物体占据+起点与方向在 D4 对称下的等价类。旧划分只证明 seed 隔离；严格几何分组尚未生成。','- 颜色/类型全局置换、镜像的数组级逆变换和可见目标对应已通过；实际环境逐步回放尚未完成。须先验证增强合法，再使用新 checkpoint 做正式结果。','- 空间多样性采样基于训练初始局部观测的占据模式，不是完整地图，也不能宣称减少已经产生的专家采集成本。','- 序列任务是固定规则解析与导航技能组合；不是原模型学会完整顺序语言。Pickup/PutNext/Unlock 未实施。','', '## 6. 下一步优先顺序','','1. 在有 MiniGrid 3.3.0 / Gymnasium 1.4.0 的环境中执行 `v2.sim replay`，检查完整轨迹合法性。','2. 三个标准环境 S6N3/S7N4/S8N6（每模型每环境300个固定测试 seed），保留课程 S6N3/S7N4 主指标；再做 S6N4/S7N3/S8N3 空间因子。','3. 执行 `v2.sim prepare`，生成严格几何分组 4200/500 及新的平衡 OOD 300（每种目标100）和序列场景。若无法达到数量，显式报告，禁止悄悄放宽。','4. 在新划分上训练四组模型，先20/50/100%，补35/65%，保证对照使用同一预处理。','5. AB/BA/ABC 连续导航、同图换目标、双通路干预和循环脱困；保留独立 verifier 和逐回合记录。','6. 与队友审阅之后才提交 team PR；课程正式主比较仍为 Concat vs FiLM，数据增强及更复杂任务单独呈现。','', '运行入口和命令详见 `v2/README.md`。当前无新增远程仓库、无队友仓库修改。']
    (out/'RESULTS_ZH.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,5.2))
    for v,g,name in arms:
        rr=[get(v,g,f) for f in [20,35,50,65,100]];x=[r['fraction'] for r in rr if r];y=[100*r['test']['mean'] for r in rr if r];err=[100*(r['test']['sd'] or 0) for r in rr if r];ax.errorbar(x,y,yerr=err,marker='o',capsize=4,label=name)
    ax.set(title='BabyAI main-v2 | Offline expert-action accuracy',xlabel='Original training demonstrations (%)',ylabel='Held-out expert action accuracy (%)',xticks=[20,35,50,65,100]);ax.grid(alpha=.22);ax.legend(loc='upper left');fig.text(.5,.005,'Mean ± sample SD, 3 model seeds. Not closed-loop success; simulator replay pending.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.035,1,1]);fig.savefig(out/'data_efficiency_offline.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
