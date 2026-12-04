PCIRU ICASSP 2027 - fixed checkpoint candidate audit (E01-E05)

使用：从仓库根目录执行（先按根目录 README 准备私有 manifest）：
  cd experiments/PCIRU_REBUTTAL_E01
  GPU_ID=0 bash run.sh smoke
  GPU_ID=0 bash run.sh pilot

smoke: idx33; pilot: idx33,44,53,104,105,125.
模型：固定 Last 端点。后6个PCIRU来自20260618正式新增6人汇总记录；基准为历史Last清单。前3个为Ours-Lite候选，Fisher关闭，不能作为完整PCIRU的正式9人结论。原论文表1与表2协议可能不同；本程序并不复现表1。
数据：Cache S4 (162/8/24)，Forget全量，Test全量，Retain固定随机1000，Validation固定随机1000用于中间特征尺度校准。不得宣称使用136/29/29。
程序不改任何原始数据、模型和源代码，严格加载所有模型参数，患者索引检查失败即退出。固定 LoRA rank=8 alpha=16，与历史代码一致。模型的完整训练配置仍需按原始日志确认。
患者级评价：每个目标患者与24个未见患者逐对进行同类别组成、同数量录音的抽样比较，1/5/10/20/50及最大可匹配量，20次重采样；聚合mean/median/max，报告有符号pairwise concordance和每次重采样绝对gap的平均值、实际对照数。不是标准跨患者IN/OUT MIA；Retrain中的目标为真实OUT，区分性不应解释成训练成员泄漏。重复采样不增加患者数。每个删除请求为统计单位；共享测试患者和原始模型使CI仅为探索性请求级bootstrap。
中间特征：fc前128维表示的配对CKA及class-conditional特征统计；leave-one-target-patient-out参考分类器用其余请求的Original(IN)/Retrain(OUT)拟合，然后评估留出目标患者。不是独立shadow-model攻击，Original与Retrain训练配方可能混杂，不能声称认证遗忘或严格独立攻击。若Original与Retrain本身无法区分，不应声称攻击无泄漏。

输出目录 results/<mode>_<time>_<pid>，上传run.log及所有CSV/JSON。不要上传患者原始ID、录音、模型权重。manifest_candidates.csv含本地伪标识，只在服务器使用；结果01_manifest_used.csv排除了该字段。
00_config.json: 实验协议；01_manifest_used.csv: 权重清单；02_request_metrics.csv: 请求级效用、JS/TV/Agreement、原始AUC、类别匹配及CKA；03_metrics_summary.csv: 请求级均值/SD/探索性CI；04_patient_pairs.csv: 请求级聚合攻击；05_patient_summary.csv: 聚合攻击汇总；06_feature_reference_scores.csv: 留一校准得分（smoke为空）；07_parameters.csv: 实际模型参数；08_feature_reference_summary.csv: 配对校准摘要（pilot）；run.log: 执行日志。
发布包的验证范围见根目录 README。
