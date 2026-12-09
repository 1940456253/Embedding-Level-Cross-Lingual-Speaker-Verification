# SITW Embeddings v2

统一命名：Encoder_Feature_Split.npz。Dev_Validation 对应原文件中的 eval（Dev 内部验证），Eval 才是官方测试集。

01_MFCC_FBank：六组，每组四个文件，共24个。02_AFSC_Extra：额外 AFSC 缓存，不参与当前六组实验。保留原始 NPZ 字节、字段及 SHA256。

manifest.csv / manifest.json 记录来源、原文件名、形状、校验值和老师代码读取路径。统一命名后不可直接替代老师原路径；可使用 restore_teacher_layout.py 恢复。

validation.json 记录 Dev 子集与 Dev All 的余弦匹配结果（不代表完整论文复现）。重复下载的旧文件按 SHA256 去重。缺少 Res2Net AFSC Dev Train/Validation（此前未提供），不影响六组 MFCC/FBank 数据。Scores 评分缓存不包含在本包。
