# 归档补充清单（内部草稿）

## 服务器（先下载，不删除原文件）

在 `/home/cxli/yunxing88` 与 `/home/cxli/paper_revision` 查找实际实验输出目录。保存最终获胜模型、各外层折模型及模型清单、训练/测试/OOF预测及超参数、随机种子与原始数据指纹、SHAP及置换重要性原始结果。R22 还需要 `A3BX3_dedup.csv`, `A3BX_dedup.csv`, `ABX3_dedup.csv`, `Combined_A3BX3_A3BX_ABX3_dedup.csv`；不要将 Master CSV 假冒为这些文件。R26 需要200万候选全量分片（以及生成/过滤审计）。在原环境执行 `python -m pip freeze` 保存完整依赖版本。大模型与候选数据优先归档 Zenodo。

## 本地 SCAPS / 历史压缩包

- `Step07_Run31_SCAPS_60devices.zip`、`Step07_SCAPS_Input_Package.zip`：回代器件定义及相关资料。
- `Step08_Rank6_Sensitivity.zip`、`Step08_MultiMaterial_Sensitivity.zip`：28组实验的输入定义及脚本。
- `Step08_1180_Automation.zip`、`Step08_291_Paired.zip`：配对器件定义、批处理及生成记录。
- `4000.zip`、`15.zip`、`16.zip`、`320.zip` 及正在运行的补充批次原始结果：保留 IV/TXT 原件，发布前按器件/模式/扫描终点整理。不要把失败结果当零效率。
- `数据集材料.zip`：原始材料库，仅作内部核查；是否可公开需确认来源及许可。

## 尚未完成

- Dataset S2 文献对照（不是只填材料名称）。
- 新增291对结果、电压复核、最终训练样本及物理异常标记。
- Run32–36 全部实际输出；全部最终图、SHAP/原生重要性/置换重要性绘图及真实输入文件。
- `CITATION.cff`：由作者确认姓名、顺序、最终论文标题、版本及 DOI 后生成。
- `LICENSE`：由作者和导师确认，不擅自指定开源许可。
- 最终 README 复现流程测试、完整环境、数据/代码公开权限检查、Zenodo DOI。

本包只用于整理已有文件，不是完整复现包；不直接作为正式公开版本。检查源代码和输出中的个人路径、账户标识、第三方材料许可及敏感内容，发布前必要时制作经审计的公开副本。
