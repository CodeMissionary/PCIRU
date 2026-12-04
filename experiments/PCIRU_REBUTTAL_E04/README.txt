PCIRU E04: 稳定性机制审计，独立于 E02/E03。
使用 E03 D_original 相同训练配方：seed=42，最多150轮，原始提前停止，固定 Last 评价。
Full / NoPCGrad / NoFisher_L2，每个患者3组，共9组。NoFisher_L2 仅取消 Fisher 加权，保留源码普通 L2 anchor。不是无锚定。
每20个全局更新步且发生repair时采样梯度（只比较联合更新步）。记录加权forget侧（包含anchor）与repair侧梯度的投影前/后余弦、负内积计数。无PCGrad仅额外计算梯度作诊断，原backward保持不变。
Fisher 漂移使用同一患者 Full 初始 Fisher 作为固定参考，在所有组按 epoch 计算，同时记录普通L2和原代码按张量mean求和的Fisher统计。Fisher估计失败或初始权重不匹配会停止。
Retain loss 为原始 capped eval 的加权 focal loss；同时输出共同训练轮数内的比较，避免只比较不同早停端点。NoFisher 跳过原 Fisher估计会改变随机数消耗，忠实保留历史消融流程，故并非严格隔离的因果实验。单seed、3患者；梯度投影不是整体稳定性证明。
Full 与历史 Last 的差值记录在 01_endpoint_metrics.csv 的 full_historical_absmax；Smoke 只有2轮，不要求复现历史端点。正式运行如不一致，应先排查再解释。
00_config.json 至 06_endpoint_summary.csv 为汇总输出；各组权重、日志、源码副本、Fisher参考留服务器。计时包含诊断额外开销，不用于论文速度对比。
GPU_ID=1 bash run.sh smoke / pilot。仅在烟测 exit=0 后运行正式实验。
