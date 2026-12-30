# The Book of QKV · 书稿复核记录

## 本版修订 / Study edition

重写中英文前言和记号说明，移除卷首的指定阅读路线以及实现和测试的独立导读。重新组织 277 道编号追问，核对题面与解答，另将 49 道讨论题和 131 道练习的解答折叠。编号追问可独立查看解答和实验。对照上一版逐一核查程序与测试文件、展示代码、出处链接、图版及章节数量。本轮在两个屏幕宽度下验证了交互，重跑了 F01、F02、F03。其余实验保留原运行记录。详见[本版检查](proof-checks.txt)。

The preface, notation and questions were revised in both languages. All 457 answer panels start closed. The 277 numbered questions also have independent experiment panels. We compared all listings and accompanying files, checked internal links and tested the new interactions at desktop and mobile widths. The new run covers F01–F03. Larger test totals below belong to earlier reviews.

## 上一版记录 / Previous review

范围为 47 章理论、104 道 Q、4 道 K 及 V01，两种语言各 156 个节点。以下是两位独立评审的核查范围、修订结果及最终校验。评审分工不同，不能把链接可访问、引文支持论断、程序可复现视为同一种证据。

## A　引文能支持哪一句话

分章核对时，将直接使用的定义、接口行为、方法与实验结果连到相应的论文、文档或随书记录。每种语言都有 302 个引用位置。其中 264 处指向 158 个不同外部地址，38 处指向随书数据。章节内重复使用一份资料时沿用同一编号。背景阅读不占编号。署名和许可记录单列。

评审 A 对照全部中英文引注的顺序、证据记录和文献信息，检查引用及延伸阅读合计 159 个文献地址的可读性，并独立回看易错的公式、图表、接口与实验。复核以具体论断为单位。页面能够打开本身不能说明它支持正文，第二次人工回看也只覆盖重点。

| 章节 | 已落实的修改 |
| --- | --- |
| T05、Q25 | RMSNorm 的定义定位到第 4 节公式 4。 |
| Q19、Q28 | 共享键值和归一化位置的定义分别定位到多查询注意力一节及对应的结构表。 |
| Q29、Q30 | 补上相同角频率的条件。整体平移保留相对角度，单独重置新片段会改变相对角度。 |
| Q31、Q34、Q82 | 区分底数、分轴频率和频带插值，校正页码与公式。位置缩放实验单列不缩放的基线。 |
| T22、T31、T32、T45 | 分开递推式与损失定义，校正 PointNet 的对称归约、SimCLR 温度和 Orca 调度的原文定位。 |
| T39、T40、T45 | 首测和复测分开报告，原始数据随包留存。 |

[逐处中英对照](citations.csv) 包含每个引用位置及其上下文。[按来源查阅](sources.csv) 合并同一 URL 的不同章节用途。参考资料与随书测算不互相代替。工程题自定的异常类型、阈值与反例由本题接口和断言说明。

## B　正文与测试是否说的是同一件事

评审 B 核对 391 个程序目录的摘要与两种语言中的全部代码链接，检查 109 份接口说明，并筛查 452 组测试导读和 277 个追问的数字与措辞。对疑点直接回看实现和断言。

| 章节 | 已落实的修改 |
| --- | --- |
| Q15 | 分清换值、换键与删列。限定新点积必须有限。异长示例只核对形状，方阵示例另查掩码与行和。 |
| Q35 | 区分训练标签和评估切片。越界没有预测，把它当零分会改变均值。独立重训四种方法，复现 11 项准确率和 1 项越界状态。计时和内存仍为所列历史记录。 |
| Q87 | 分开六格示例与四格断言。沿祖先更新与向下读子树的代价分别由路径深度和子树大小决定。 |
| T38 | 明确硬标签来自教师，留出集测到的是师生一致性。区分矩阵与偏置，说明已有断言无法单独验证 0.25 这个比例。 |
| Q02、Q58、Q68、Q80、Q84 | 修正列统计、相反查询、空文档、旧计时上限、量化尺度存储和长序列测试的说明。 |

[本轮程序记录](review-rerun.txt) 覆盖 Q02、Q04、Q11、Q15、Q35、Q47、Q58、Q68、Q70、Q72、Q75、Q78、Q80、Q82、Q84、Q87、Q94，共 382 项通过。Q75 有一项需要 CUDA，未运行。F227 至 F230 另行通过。独立评审重复执行的 Q15、Q35 和 Q87 未重复计数。[上版运行结果](runs.csv) 单独保存，本轮没有复跑全部历史实验。

## 成稿校验

[检查记录](reading-edition-checks.txt) 包含每一版的程序文本逐项比对、引用往返、宽度和可见文件名检查。390 与 1280 像素下分别从 T12、T38、Q15 和 Q87 点入来源再返回，另核对了 Q15 中含有程序路径的代码复制结果。全部 1,118 份程序与测试文本逐一对照原件，9 幅图在每种语言下保留。网站和知识关系图不在本次修改范围内。

## English review summary

Across 156 nodes per language, each of 302 citation positions is mapped to its passage, source and locator. Of these, 264 use external sources and 38 refer to experimental records. The first reviewer checked citation alignment across both editions and the availability of the 159 unique external reading links. Selected equations, figures, interface rules and recorded results received a second substantive check. The second reviewer checked source identity, signatures and test descriptions against the programs, then examined discrepancies and reran representative cases. See the tables and linked records above for scope.

The current rerun passed 382 tests across 17 problems, with one CUDA-only skip in Q75. The four F227–F230 experiments also completed. The independent Q35 replication reproduced all eleven accuracies and the one out-of-range outcome. Earlier test results and hardware timings remain separately identified. The editorial work did not alter any of the 1,118 Python files in the examples directory.

