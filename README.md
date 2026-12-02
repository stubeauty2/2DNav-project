# 2DNav-project

## 导航入口与代码分工

三套数据集共用 [导航主循环](navcore/navigation.py)。[navcore/runner.py](navcore/runner.py) 负责创建环境、调用初始化、接入感知服务和运行策略。目标搜索和复核使用 [证据模块](navcore/target_evidence.py)，可选的历史检索与纠偏使用 [历史模块](navcore/history.py)。

| 数据集 | 提示词 | 适配与评分 |
|---|---|---|
| AVDN | [初始化、决策和复核](AVDN/prompts.py) | [公开输入与地理坐标](AVDN/adapter.py)，[动作与候选框](AVDN/navigation.py)。终点投影框 IoU > 0.4 |
| CityNav | [初始化、决策和复核](CityNav/prompts.py) | [地标目录与坐标](CityNav/adapter.py)，[地标视图与复核](CityNav/navigation.py)。提交的目标中心距真值 ≤ 20 m |
| SatNav | [路线、决策和复核](SatNav/prompts.py) | [GeoTIFF 栅格与坐标](SatNav/adapter.py)，[路线和停止动作](SatNav/navigation.py)。确认目标且实际停点距真值 ≤ 30 m |

`python -m navcore <dataset> baseline --help` 显示从公开起点输入进行一条全在线基线运行的参数。每次指定新的输出目录。初始化、导航、取证和复核都调用 `qwen3.7-flash`，设为 `temperature=0`、`top_k=1`、`seed=1234`。沿用历史消融的 `off` 定义，关闭历史模块，保留常规 SAM3 / DINO、裁剪和目标复核。SatNav 对距离和转向都明确的指令启用现有路线约束，让首段探索靠近指令终点。其他路线仍使用相应的视觉和语义搜索。

三个数据集的源码都直接放在包根目录。导航统一使用 `python -m navcore <dataset>`；AVDN 和 CityNav 的初始化批处理分别使用 `python -m AVDN.initialization` 和 `python -m CityNav.initialization`。两者共用 [初始化批处理](navcore/initialization.py)、[模型传输](navcore/transport.py)、[视图与裁剪](navcore/views.py)、[局部感知服务](navcore/grounding.py) 和 [离线评测](navcore/evaluate.py)。SatNav 的下载和审计脚本在 [experiments/satnav](experiments/satnav)，三个数据集的运行回归测试在 [tests/navigation](tests/navigation)。

[全量复现实验](experiments/baseline_stability.py)固定 432 / 500 / 100 条指令与源码快照。对同一输出根目录依次执行 `python -m experiments.baseline_stability prepare --root <new-root>`、`run --root <new-root>` 和 `report --root <new-root>`。两轮都要完成后才计算差值，并核对所有在线回答与 HTTP 请求。三套数据分别验收，成功率轮间差值上限为 **2 个百分点**。

目录重构的逐条核验使用 `python -m experiments.baseline_equivalence --reference <全量在线目录> --candidate <新布局冻结目录> --output <核验目录> --follow`。核验从公开输入重建每条轨迹，逐次对照发给模型的完整请求及感知工具的输入图像，再对照动作轨迹、提交结果和评分。核验只读已记录的回答。需要新回答的实测使用单独的在线目录。

### 2026-12-01 纯基线双轮全量实测

所有模型阶段均使用 Qwen 3.7 Flash。每条轨迹从起点独立在线初始化。验收要求两轮各自达到预设历史成功数，且两轮成功率相差最多 2 个百分点。[冻结协议](out/baseline_flash_stability/v1/protocol.json) · [逐条在线成绩](out/baseline_flash_stability/v1/report.json)

| 数据集 | 历史参照 | 第一轮 | 第二轮 | 相差（百分点） | 验收 |
|---|---:|---:|---:|---:|---|
| AVDN | 79/432 | 83/432（19.21%） | 71/432（16.44%） | 2.78 | 第二轮低于参照，差值超限 |
| CityNav | 144/500 | 73/500（14.60%） | 73/500（14.60%） | 0.00 | 两轮均低于参照 |
| SatNav | 44/100 | 44/100（44.00%） | 45/100（45.00%） | 1.00 | 通过 |

CityNav 的历史参照在相同 500 条上使用 Qwen 3.7 Plus 主决策、Flash 复核、预生成初始化和部分请求前缀复用。当前两轮各有 86 条以接口格式错误终止。离线检查发现，其中 85 条和 86 条在最后三次尝试中至少有一次可通过合并说明性文本字段得到合法复核动作。字段整理保留模型的原判定和确认框。这些轨迹后续会如何导航仍需独立在线验证。[历史评测](out/keyframe_history/full_1032/results.json) · [配对诊断](out/baseline_flash_stability/refactor-qa/paired-diagnosis.json)

CityNav 的两次 Flash 基线有 37 条共同成功，两轮还各自成功了 36 条对方失败的指令。按归档 Plus、Flash 第一轮、Flash 第二轮的顺序，首帧覆盖目标中心的分别为 52、54、54 条，整个导航过程曾覆盖目标的分别为 379、222、229 条，曾提出距真值 20 米以内候选的分别为 211、114、117 条。首次探索使用公开地标的轨迹数分别为 204、12、12。视野覆盖只在轨迹结束后计算。[探索轨迹统计](out/baseline_flash_stability/development/city-exploration.json) · [候选与最终定位](out/baseline_flash_stability/development/localization-diagnosis.json)

### 2026-12-02 三数据集 Flash 五档历史消融

每个数据集都从关闭历史开始，依次开启关键帧检索、纠偏与分支恢复、主动视点比较、跨视图实例对应。AVDN 使用公开起始航向和已走过的轨迹，CityNav 用指令点名的地标检索已交付的历史相机并计算未观察的地标区域，SatNav 在路线允许的搜索阶段检索和纠偏。每档均从公开起点独立在线初始化，取证工具、复核模型和步数上限在同一数据集各档一致。CityNav 的首步地标选项及复核字段整理也同时用于关闭历史的对照。正式集为 432、500、100 条。CityNav 另有地图互斥的 32 条开发指令和 32 条保留指令，两者都使用关闭历史和完整历史做配对。[冻结协议](out/adapted_history_flash_20261202/protocol.json) · [运行与评分](experiments/adapted_history_study.py)

CityNav 开发集的定位成功数由 5/32 升至 6/32，改对 3 条、改错 2 条。独立保留集由 7/32 升至 10/32，改对 5 条、改错 2 条。两组配对差值的 95% 指令抽样区间分别为 [−9.38, +15.63] 和 [−6.25, +25.00] 个百分点。开发集有过目标主视野覆盖的指令从 15 增到 18，保留集从 19 增到 22。保留集有一条公开起点超出影像约 0.14 米，两档均单独在线初始化并计为失败。正式集 500 个起点均在影像范围内。[开发集](out/adapted_history_flash_20261202/development/report.json) · [独立保留集](out/adapted_history_flash_20261202/holdout/report.json) · [起点核查](out/adapted_history_flash_20261202/launch-audit.json)

论文的主消融统一使用 Flash。若检验方法能否迁移至 Plus，可在同一 CityNav 500 条上用冻结适配器各跑一遍关闭历史与完整历史，仅切换主决策模型，初始化、取证与复核仍用 Flash，再比较两个主模型各自的配对增益。旧 Plus 与前两轮 Flash 分别有 494 条和 496 条能对齐首次决策。两次对照中系统提示词均一致，进入决策的初始化字段完全相同的各有 0 条，首张图像相同的分别有 340 条和 339 条。因此旧结果能描述两套系统的表现差距，单独更换主决策模型的效果需要在同一套适配代码和初始化协议上测量。[首轮输入逐项核对](out/adapted_history_flash_20261202/archived-citynav-first-decision.json)

原始标注核验显示，AVDN 的 432 条来自 65 张地图，CityNav 正式集的 500 条来自 6 个街区，每个街区有 21 至 185 条，SatNav 的 100 条来自 38 个场景。除按指令计算配对差值和置信区间，逐地图读数也报告改对、改错的条数，以及依次去掉一个街区后的成功率差值。CityNav 的 32 条开发指令和 32 条保留指令中，各有 31 条在两次发送相同初始化请求后得到不同的回答文本和解析结果。保留集的完整历史在 28 条中向模型提供检索信息，在 24 条中到达选定视点并取得了后续比较的回答。[地图及样本来源](out/adapted_history_flash_20261202/native-input-audit.json) · [独立调用核查](out/adapted_history_flash_20261202/validation-calls.json) · [保留集的动作与街区读数](out/adapted_history_flash_20261202/holdout/mechanism-readout.json)

12 月 2 日 06:01 至 06:02，服务端集中拒绝请求，同一地址的最小请求也返回 `HTTP 400 / Arrearage`。当时可保留 4,097 条正式轨迹，AVDN、CityNav、SatNav 分别还有 456、520、87 条需要从起点独立补跑。受影响的 1,063 条中，1,032 条没有收到初始化回答，31 条只获得了部分回答。按请求日志登记原始尝试，各档使用相同的排除规则。运行 `python -m experiments.adapted_history_study status --panel formal` 可查看有效进度。账户恢复后须先用同一地址取得真实模型回答，再续跑剩余任务。正式评分会等到这些指令全部完成。[逐档续跑清单](out/adapted_history_flash_20261202/service-incident/manifest.json) · [服务端错误](out/adapted_history_flash_20261202/service-incident/probe-060534757402.json)

### 三个数据集目录展平验证

展平后的源码在相同回答和感知输出下重放全部 2,064 条轨迹。24,629 次模型请求、7,619 次感知请求、动作轨迹和逐条成功判定均一致。[逐条等价性核验](out/baseline_flash_stability/flat-equivalence/report.json)

新布局另外在每个数据集预先选定 1 条指令，各独立在线执行 2 次。9 次初始化和 42 次导航、取证或复核请求均取得新回答，AVDN 为 0/2，CityNav 为 0/2，SatNav 为 2/2。另用两张已记录图像实际运行新入口的 DINO 和 SAM3，6 个和 24 个候选及相应掩码与记录一致。[新布局在线实测](out/baseline_flash_stability/flat-smoke/live-report.json) · [感知服务核验](out/baseline_flash_stability/refactor-qa/flat-grounding.json)

### 四档各自从零调用在线模型

早期 AVDN 和 SatNav 四档消融的完整配置使用 `--history-policy transition_retrieval+branch_correction+course_frontier --decision-model qwen3.7-flash --model qwen3.7-flash --target-evidence active`。四档共用相同的起始信息、导航轮数上限与请求上限。[组件定义与各划分配对结果](#基于起点方位的双视图检查与未查分支的恢复)

独立在线复跑覆盖 AVDN `test_unseen_full` 432 条和 SatNav 标准集 100 条，同一批指令在关闭历史、加入关键帧、再加纠偏与分支恢复、最后加主动视点检查四档各运行一次。每档都从原始公开指令、起飞视点和朝向重新调用 Qwen 3.7 Flash 完成初始化。主决策、格式纠正、取证中的模型判别与独立视觉复核也逐次在线请求。SAM、Grounding DINO、几何裁剪与真值评分在本地执行。原始输入、模型、采样温度和轮次上限跨组一致。

每条已接纳轨迹分别记录 HTTPS 请求散列、独立调用编号和回答散列。审计逐一核对初始化和导航回答，检查跨全部轨迹的调用编号唯一、模型请求日志完整、复用数为零，并统计同一条初始化请求在四次发送后得到不同文本和不同解析的频数。中断重试新建目录并从初始化开始，先前尝试保留。首批两条指令、四档共八条都计入全量实验。[固定样本与协议](out/fresh_flash_four/protocol.json) · [独立在线执行与审计](experiments/fresh_history_study.py)

并发单位是一条独立轨迹，每条轨迹内部按真实观察顺序执行。调度器停发新任务、等待在途任务写入核验记录，再扩大进程池。8、16、24 路各取一个连续 3 分钟窗口，分别完成 47、79、129 条轨迹，对应 538、973、1,426 次收到 HTTP 200 的模型请求。窗口中的路线不同，吞吐用于估计运行时间。[8 与 16 路测量](out/fresh_flash_four/concurrency-throughput.json) · [24 路测量](out/fresh_flash_four/concurrency-24-throughput.json)

| 独立在线标准集 | 关闭历史 | 加关键帧检索 | 再加纠偏与分支恢复 | 再加主动视点检查 |
| --- | ---: | ---: | ---: | ---: |
| AVDN，432 条，IoU > 0.4 | 72（16.67%） | 76（17.59%） | 84（19.44%） | 81（18.75%） |
| SatNav，100 条，确认目标且实际停点误差 ≤ 30 m | 34（34%） | 37（37%） | 44（44%） | 44（44%） |

三次增量在 AVDN 上分别改对/改错 26/22、28/20、21/24 条，在 SatNav 上分别为 10/7、10/3、7/7 条。完整配置相对关闭历史提升 2.08 与 10.00 个百分点。按任务配对的双侧精确 McNemar 检验分别为 0.2110 与 0.0414，未校正多重比较。每档独立跑一遍，完整配置在两套数据上的点估计均较高，最后一个组件的单独增益未在本轮复现。先前复用相同请求前缀的标准集结果为 AVDN 81 → 89 → 94 → 98、SatNav 39 → 42 → 43 → 49。[全在线逐条结果、配对统计及旧版对照](out/fresh_flash_four/result.json)

2,128 条计分轨迹共获得 23,848 次可对应独立 HTTP 发送记录的模型回答，含 3,344 次初始化和 20,504 次导航阶段回答，复用为 0。4 条在规定的在线格式修正次数后仍未得到有效初始化，均计失败，其中 AVDN 关闭历史 2 条、仅检索 1 条，SatNav 完整配置 1 条。计分轨迹有 23,898 次 HTTP 尝试；另有 5 个未纳入评分的尝试目录，记录了 46 次在线回答。首批有 6 条在导航结束后遇到本地 Python 3.9 核验兼容性错误，修复后直接核对这些轨迹已取得的在线凭据。全量期间另有 1 条未收到可用导航回答，从初始化重新执行。[调用审计与作废尝试计数](out/fresh_flash_four/result.json) · [首批零复用审计](out/fresh_flash_four/pilot-audit.json)

532 条指令均以相同的首次初始化请求分别发送四遍，531 条出现两种或更多回答文本，530 条的解析输出不同，包含目标描述措辞的变化。运行中另找到 81 组跨配置、发送内容逐字节相同的导航请求，全部出现不同文本。事后按公开指令核对，222 条 AVDN 指令未给出唯一的起点钟点方位，最后一档在这些路线中没有触发方位检查。与上一档逐条比较，精确前缀实验中 222 条成败完全一致，全在线实验中有 11 条由错到对、12 条由对到错。这部分差异在新增组件无法介入时也会出现。其余 210 条具备触发条件，实际触发 33 条，该组改对 10 条、改错 12 条。[方位触发条件与两种评测对照](out/fresh_flash_four/avdn-bearing-diagnosis.json)

在完整配置实际触发检查的 33 条 AVDN 轨迹中，移动前尚未复核的草案有 2 条超过 IoU 门槛，移动、比较及独立复核之后最终有 7 条超过门槛。12 条轨迹通过移动首次让两张对照图中的后一张完整包含标注终点区域，其中 6 条最终定位成功。这是同一次运行内部的可见范围和候选质量诊断。上一档的端到端成功数仍以其自己的独立运行计分。[新旧视野、未复核草案和最终定位的逐条测量](out/fresh_flash_four/avdn-probe-readout.json)

### 新旧相机视图配准

AVDN 换视点后首次完整覆盖标注区域的 12 条轨迹中，6 条成功。其余 6 条里，2 条只在旧图提交了候选，3 条在新图提交了候选但所有候选的 IoU 均未超过 0.4，1 条在复核前达到 0.448，复核后变为 0.395。这些数值来自已结束的在线轨迹，使用标注的诊断代码独立于导航算法。[逐条候选与最终定位](out/fresh_flash_four/registered-view-diagnosis.json)

新增可独立开关的历史组件 `view_registration`。比较历史候选时，用两次观测的像素到地面变换，将旧图和其有效像素掩码投影到当前相机。模型看到并排的两张图，同一像素位置对应同一地面位置。青线标出共同可见区域与本次新增区域的边界，橙线标出旧候选仍在画面内的部分。两图共同覆盖当前有效像素的 5% 至 95% 时提供此提示，动作坐标仍取自原始相机。该提示随已有导航决策请求发出，使用真实移动后的两帧比较、历史候选回看、或上一轮尚有异议的目标框。独立目标复核沿用原有流程。[组件实现](navcore/history_registration.py)

在已有明确要求比较两帧的轨迹上，本地按真实图像和有效掩码核对，AVDN 的 33/33 条、SatNav 的 6/8 条能生成配准图。这里统计的是可生成图的轨迹数，新版成功率仍需独立在线验证。[诊断入口](experiments/registered_view_diagnosis.py) · [AVDN 示例](out/registered_view_dev/examples/AVDN.png) · [SatNav 示例](out/registered_view_dev/examples/SatNav.png)

开发对照锁定 AVDN 32 条和 SatNav 32 条。AVDN 每张地图取一条，其中 7 张地图此前未用于实验。SatNav 每条航线取一条，两个验证划分各占 16 条，四个难度各占 8 条。公开输入与评分真值分别保存。已在本地从公开数据构造全部 64 条的首次初始化请求，导入冻结源码并检查 Windows 多进程下的两组和三组调度。两组比较纠偏版和新版，三组另纳入旧版主动视点检查。正式运行通过 `python -m experiments.registered_view_study run --groups 2 --workers 24` 或 `--groups 3` 选择范围，结束后用同一入口的 `audit` 命令核对真实调用、增减样本和组件实际触发次数。[实验配置](out/registered_view_dev/design.json) · [本地输入核验](out/registered_view_dev/preflight.json) · [实验入口](experiments/registered_view_study.py)

### 按候选可区分程度选取视点，按跨图对应关系检索实例

`information_frontier` 在导航主模型给出尚未获得异视点佐证的候选时工作。起点方位冲突、同类实例竞争或重复的复核异议可以触发检查。算法在同一地面坐标系中表示原候选、相互去重的竞争候选和一个尚未观测的前方区域。对每个可达视点，在各个假设的代表点上估计可见概率，再用二元互信息度量一次观测能区分多少假设。以停留原位为参照，视点的增益为互信息之差加上 0.45 倍新增覆盖比例，再扣除 0.12 倍按视野高度归一的位移。可达性、有效面积和与当前视野的重叠是硬约束。射线和统计路线在进入可搜索区域后使用控制器实际可执行的下一视点。每条轨迹最多执行一次前探，保存原候选供下一轮比较和独立复核。[选点与触发条件](navcore/history_course.py)

`instance_registration` 将历史图像和有效掩码对齐到当前相机。当两个视点都包含检测候选时，算法根据地面 IoU、中心距离、面积比和局部 RGB 直方图建立匹配分数。每帧保留最多六个去重假设，通过带空匹配的动态规划求全局一对一对应。再逐一禁止最优解中的边并重新求解，若总分变化过小，就保留该对应的不确定性。模型同时看到配准图、原始相机的候选及周边裁剪，可区分重复出现的物体、之前看不到的区域和仍然有歧义的对应。配准提示随现有导航请求发送，每条轨迹最多两次；定位和独立复核使用原始相机坐标。[跨图对应与局部视觉比较](navcore/history_registration.py)

本轮评测在 AVDN 432 条与 SatNav 100 条上累计开启关键帧检索、动作纠偏与分支恢复、信息增益选点、实例对应配准，加上关闭历史共五档、2,660 条轨迹。每档分别从原始公开输入初始化，决策与复核均重新在线调用 Qwen 3.7 Flash。目标证据策略固定为 `active`。标准集曾用于前一版的失败分析。[冻结协议](out/info_flash_full/protocol.json) · [全量评测入口](experiments/information_history_study.py)

| 全量独立在线，每档一遍 | 关闭历史 | 加关键帧检索 | 再加纠偏与分支恢复 | 再加信息增益选点 | 再加实例对应配准 |
|---|---:|---:|---:|---:|---:|
| AVDN，432 条，IoU > 0.4 | 79（18.29%） | 78（18.06%） | 73（16.90%） | 90（20.83%） | **94（21.76%）** |
| SatNav，100 条，确认目标且实际停点误差 ≤ 30 m | 44（44%） | 37（37%） | 40（40%） | 41（41%） | **45（45%）** |

加入信息增益选点后，AVDN 改对 39 条、改错 22 条，SatNav 改对 7 条、改错 6 条；进一步加入实例配准后，两套数据的改对/改错分别为 33/29 和 8/4。四个对应的双侧精确 McNemar 检验分别为 0.0396、1.0000、0.7035、0.3877，均未做多重比较校正。与上一轮独立在线的旧完整配置相比，本轮完整配置净增 AVDN 13 条、SatNav 1 条，关闭历史的成绩也从 72 与 34 变为 79 与 44。后两个组件的单次点估计在两套数据上均逐步上升，整条消融曲线没有逐级上升。[逐条结果与配对检验](out/info_flash_full/result.json)

完整配置在 AVDN 的 308 条和 SatNav 的 16 条实际移动到了选定视点，分别有 331 和 41 条轨迹收到配准提示。独立评分从原始标注、AVDN 最终相机框和 SatNav 末次实际位姿重算，全部逐条吻合。计分轨迹取得 4,009 次初始化回答与 26,078 次导航阶段回答，复用数为零。AVDN 仅检索档及信息增益选点档各有一次初始化失败，均计入分母。另有两条发生接口异常的尝试作废，保留其 30 次回答记录，同一任务从初始化重新运行。[独立评分与实际执行核对](out/info_flash_full/verified-readout.json)

## Qwen 3.7 Flash 历史组件消融

本组消融覆盖 AVDN `test_unseen_full` 的 432 条和项目 SatNav 基准的 100 条。导航决策和独立复核均使用 `qwen3.7-flash`，各组固定 `--target-evidence active`。每个数据集按 ID 哈希排序，前 32 条用于开发，余下 400 条 AVDN 和 68 条 SatNav 用于验证。初版在冻结后首次评估这 468 条，修订版沿用同一批验证样本。

| 组件开关 | 使用的历史 | 对下一次决策的影响 |
|---|---|---|
| `retrieval` | 访问足迹、指令词、已确认地标和转向帧对 | 复议路线动作时，按新增覆盖和指令匹配检索至多两张原朝向照片，和北向拼图一起送入决策。当候选靠近画面边缘，或先前出现过复核异议时，将同一地面区域投影到两张有足够覆盖的真实相机图，供比较和细化 |
| `correction` | 已走航段、越界动作和重复复核时的实际位移 | 修正持续偏航或回退到已观察分支，将越界位移投影到可达方向。若指令要求前进、同一视角反复复核、轨迹又从未沿指定方向走出足够距离，执行一次限幅前进 |
| `recall` | 绑定到地面位置的历史目标框、复核意见和真实近景 | 用地面 IoU 关联旧提议，否决框阈值为 0.55，存疑框为 0.70。同一视点上须有框范围变化、足够位移或多轮复核记录，跨视点转移异议须有两个不同视角的记录。出现新 Zoom 或候选对照后，优先让复核模型检查新证据 |
| `frontier` | 已观测地面、存疑区域、已否决区域和历史画面中的待查候选 | 原地或相邻视点反复查找失败时，比较可达视点的新增覆盖、存疑区域保留率和已否决区域的重复曝光。临近结束或准备放弃时，也可重读一张比当前视野更完整地呈现待查候选的历史相机图 |

视点规划对每个候选位移预测下一相机的地面足迹，用 `新增覆盖率 + 0.60 × 存疑区保留率 − 0.45 × 否决区重复曝光率 + 0.25 × 指令方向对齐度 − 0.10 × 相对步长` 排序。新增覆盖率按下一视野面积归一化，后两种区域比例各自按该类历史区域的面积归一化。候选至少覆盖 12% 新地面。有存疑区域时，还须保留其中至少 25%。历史模块提出观察位置，由各数据集的动作控制器执行，目标身份由后续图像复核决定。SatNav 启用语言搜索先验时，控制器仍依照该先验执行搜索移动。

任意子集可用 `+` 连接。历史相机提供的目标框仍须经过独立复核。兼容选项 `keyframe` 重现此前的关键帧检索与几何纠偏策略。实验入口固定模型、样本排序及公开输入，并保存各组运行源码。模型输入相同时，优先复用相邻对照组的回答。若其他归档与已经执行的全部请求和回答也一致，可以继续复用其匹配的分支。分歧后没有匹配记录的请求在线执行。所有复用均验证提示、原图哈希和模型设置。中断和传输错误保留原尝试，继续同一批 ID。评测标签只由独立的 `report` 阶段读取。

```powershell
python -m experiments.history_ablation run --out out/flash_history_reproduction --datasets AVDN SatNav --split development
python -m experiments.history_ablation run --out out/flash_history_reproduction --datasets AVDN SatNav --split holdout
python -m experiments.history_ablation report --out out/flash_history_reproduction --datasets AVDN SatNav --split all
python -m experiments.history_ablation audit --out out/flash_history_reproduction --datasets AVDN SatNav
```

逐级对照依次开启表中的四个组件，基础组保留导航本身的普通上下文。报告分别统计 AVDN 严格 IoU > 0.4 和 SatNav 确认目标且实际停点误差 ≤ 30 m 的成功数，以及相邻两组逐条改对、改错的数量。[历史策略](navcore/history.py) · [复核记忆和视点规划](navcore/history_search.py) · [配对实验与评分](experiments/history_ablation.py)

冻结修订版的全量和验证集成功数如下。每一行都在上一行的基础上增加一个组件。[版本与样本协议](out/history_components_flash/paired_components/selection.json) · [逐轨迹结果与配对统计](out/history_components_flash/paired_components/scores.json)

| 累计启用的历史组件 | AVDN 全量 /432 | SatNav 全量 /100 | AVDN 验证 /400 | SatNav 验证 /68 |
|---|---:|---:|---:|---:|
| 基础导航 | 81 | 39 | 75 | 23 |
| 加关键帧检索 | 81 | 39 | 75 | 22 |
| 加航迹纠偏 | 90 | 40 | 82 | 23 |
| 加空间复核记忆 | 93 | 41 | 84 | 23 |
| 加视点规划与历史回看 | **94** | **44** | **85** | **26** |

完整配置在 AVDN 上由 18.75% 升至 21.76%，逐条比较有 18 条改对、5 条改错。在 SatNav 上由 39% 升至 44%，有 5 条改对，原有的 39 条成功全部保留。两组全量配对的双侧精确 McNemar 检验分别为 `p = 0.0106` 和 `p = 0.0625`，均为未校正的探索性比较。单加关键帧时，AVDN 的成功样本集合相同，SatNav 有 1 条改对、1 条改错。基础导航在 AVDN 的 327/432 条轨迹中只访问一个主相机位姿，其中 217 条在首轮的唯一一次复核时即确认目标，只有 59 条达到 IoU 成功标准。这 158 条定位失败发生在积累跨视角历史之前。SatNav 有 96/100 条访问过多个主相机位姿。[轨迹与模型审计](out/history_components_flash/paired_components/audit.json)

逐项移除实验保留其他三个组件，用同一批轨迹比较被移除组件在完整系统中的条件贡献。[移除实验记录](out/history_components_flash/paired_leave_one_out/removals.json)

| 配置 | AVDN 成功数 /432 | SatNav 成功数 /100 |
|---|---:|---:|
| 全部启用 | **94** | **44** |
| 移除关键帧检索 | 93 | 42 |
| 移除航迹纠偏 | 86 | 44 |
| 移除空间复核记忆 | 91 | 44 |
| 移除视点规划与历史回看 | 93 | 41 |

查看主实验和移除关键帧的结果后，又固定了“基础导航 → 纠偏 → 复核记忆 → 视点规划 → 关键帧”的顺序。AVDN 为 81→90→93→94→94，SatNav 为 39→39→39→43→44。每一步优先与本次顺序的上一组共享模型回答。因分叉后模型重新生成回答，三项开启而关闭关键帧的配置在移除实验中为 93/42，在顺序补测中为 94/43。两张表各自使用本表的配对轨迹。该补测沿用原样本，属于探索性的顺序分析。[补测协议](out/history_components_flash/retrieval_last/selection.json) · [顺序补测结果](out/history_components_flash/retrieval_last/scores.json)

初版完整配置得到 AVDN 88/432 和 SatNav 42/100。修订版加入跨视角的候选几何对齐，并为复核意见设置重用条件。两版共用同一批验证样本。[初版冻结记录](out/history_components_flash/avdn_satnav_view_search/selection.json) · [初版全量结果](out/history_components_flash/avdn_satnav_view_search/scores.json)

另在开发集考察过从同一位姿取回高分辨率历史近景。单开检索时，AVDN 为 6→6/32，SatNav 为 16→17/32。按预先写定的准入条件，保留上表修订版，该扩展止于开发集。[开发判据与结果](out/history_components_flash/detail_keyframes_development/development-decision.json)

### 关键帧中的未查区域与独立路线验证

本轮完整配置使用 `--history-policy retrieval+correction+recall+frontier --target-evidence active`。基础导航使用 `--history-policy off`。两组均指定 `--decision-model qwen3.7-flash --model qwen3.7-flash`。

当前的 `retrieval` 同时支持循环内关键帧检索和一次未查区域回看。常规导航和目标取证结束、仍未得到最终定位且请求额度足够时，算法把历史复核框投影到共同的地面坐标系，计算每个候选区域仍未检查的面积比例。它结合检测支持度、可见面积及视角互补性，从至多两张真实相机图中选出至多五个区域。决策模型可以在原图上提出一个新框。新框必须经过原有的独立近景复核，SatNav 继续执行实际停止动作。新增回看与原导航共享轮数和请求上限。[关键帧回看](navcore/history_search.py) · [版本与准入条件](out/history_components_flash/unresolved_archive/selection.json)

五组均使用 Qwen 3.7 Flash 决策和复核，目标证据固定为 `active`。下表每行在上一行的基础上开启一个组件。主评测采用 AVDN 严格 IoU > 0.4、SatNav 确认目标且实际停点误差 ≤ 30 m。补充验证使用相同判据，样本预先选自另一批路线。[主评测逐条配对](out/history_components_flash/unresolved_archive/scores.json) · [补充验证逐条配对](out/history_components_flash/unresolved_archive/replication/scores.json)

| 累计开启的历史组件 | AVDN 主评测 /432 | SatNav 主评测 /100 | AVDN 新路线 /32 | SatNav 新路线 /32 |
|---|---:|---:|---:|---:|
| 基础导航 | 81 | 39 | 8 | 11 |
| 加关键帧检索与回看 | 82 | 39 | 8 | 12 |
| 加航迹纠偏 | 91 | 40 | 8 | 12 |
| 加空间复核记忆 | 94 | 41 | 8 | 11 |
| 加视点规划 | **94** | **44** | **9** | **11** |

主评测中，完整方法相对基础导航在 AVDN 改对 18 条、改错 5 条，在 SatNav 改对 5 条、改错 0 条。单开检索时，新增回看在 AVDN 触发 81 次，得到 20 次新候选复核、6 次模型确认。达到 IoU 阈值的 1 条使用了两个不同位姿的原始相机图。在 SatNav 触发 19 次，得到 2 次新候选复核，两次均未确认。最后一步视点规划在 AVDN 改对和改错各 2 条，在 SatNav 改对 3 条。原主评测的 400/68 条验证划分沿用前版样本，五组成功数依次为 AVDN 75→76→83→85→85、SatNav 23→22→23→23→26。[主评测审计，2,660 条策略轨迹](out/history_components_flash/unresolved_archive/audit.json)

补充验证的 AVDN 32 条来自 `val_unseen_full` 的 19 张地图，均与主测试地图分离。SatNav 选取 32 条与主基准不重叠的轨迹，在 `val_seen` 和 `val_unseen` 的四个难度等级各抽 4 条。五组共享重新生成的 Flash 初始化。AVDN 有一条明确的绝对角度补了单位，另一条使用通过协议校验的答案字段。SatNav 的路线先验按训练集指令中明确写出的距离和角度重新计算。完整方法在这批新路线中，AVDN 改对 1 条，SatNav 改对和改错各 1 条。主评测和补充验证分别计分。[样本清单](out/history_components_flash/disjoint_routes/selection.json) · [补充验证审计，320 条策略轨迹](out/history_components_flash/unresolved_archive/replication/audit.json)

进一步在原开发集测试过两项变化。检索窗口外的候选若至少八成面积可见且此前未查，可进入原生复核。视点规划也对未复核检测候选在新视野中的可见比例加权。两套数据各 32 条、四个累积配置，相对上一版的逐条成功与失败均相同。按事先固定的准入条件，该变体止于开发集。[开发集判据](out/history_components_flash/hypothesis_views_development/selection.json) · [开发集对照](out/history_components_flash/hypothesis_views_development/development-decision.json)

在当前完整方法上分别移除关键帧、纠偏、复核记忆和视点规划，AVDN 的成功数依次为 93、86、91、94，SatNav 依次为 42、44、44、41。开发集也分别单开了这四项。AVDN 的基础导航为 6/32，四项单开分别为 6、8、9、7。SatNav 的基础导航为 16/32，四项单开分别为 17、16、17、16。空间复核记忆是这一开发划分中唯一在两个数据集单开均有增益的组件。[当前版本逐项移除](out/history_components_flash/unresolved_archive/leave_one_out/removals.json) · [开发集单开对照](out/history_components_flash/unresolved_archive/single_components_development/fixed-control-development.json)

顺序分析固定每个开关组合的逐条预测，并枚举四项组件的 24 种排列。两个已测配置若相隔 $k$ 次添加，要使每一步严格上升，每个数据集的成功数就必须至少增加 $k$ 条。原开发集从基础到完整方法净增 3 条 AVDN、2 条 SatNav，新路线净增 1 条 AVDN、0 条 SatNav。在这两批固定预测上，全部 24 种顺序均无法满足四步严格上升。[顺序判定代码](experiments/history_orders.py) · [预先固定的比较规则](out/history_components_flash/unresolved_archive/order_analysis/selection.json)

在 432/100 条主评测上，可由首尾两步判定全部 24 种顺序。单开关键帧、纠偏、复核记忆、视点规划，AVDN 分别成功 82、90、86、83 条，SatNav 分别成功 39、39、39、41 条。要让第一步在两套数据都上升，只能先加视点规划。逐项移除实验表明，要让最后一步在两套数据都上升，只能最后加关键帧。于是中间的纠偏和复核记忆两步合计须把 SatNav 从 41 条提高到 42 条，两步只有 1 条净增，无法各自严格提高。这个结论对应本次冻结预测。单开视点规划的 21 条传输中断轨迹保留原记录，并用原 ID 和有效请求前缀续跑，全部取得干净的执行记录。[主评测单开对照](out/history_components_flash/unresolved_archive/order_analysis/fixed-control.json) · [全部顺序和逐个判据](out/history_components_flash/unresolved_archive/order_analysis/orders.json)

### 主动观测路线地标的历史检索

`landmark_retrieval` 在常规循环中从公开指令、飞行员先前的陈述和终点空间关系提取至多三个参照物，并使用当前轮剩余的感知工具次数定位它们。检测框随原相机位姿投影到共同地面坐标。动态规划在地标顺序和相机访问顺序一致的观测间选取路径，得分使用检测置信度、不同位姿的重合支持，以及相机位移与地标排列方向的一致性。决策模型可取回一张支持该路径的原始历史图像，并查看候选与终点参照物的距离。地标探测与最终目标独立复核各自保留来源。[历史实现](navcore/history_route_map.py) · [开发实验设计](out/history_components_flash/landmark_progress/design.json)

开发路线来自未用于前几轮实验的训练地图与轨迹，两套数据各 32 条。主决策和独立复核均为 Qwen 3.7 Flash，目标证据为 `active`。下表每格按基础导航、检索、再加纠偏、再加空间复核记忆、再加视点规划排列。AVDN 采用严格 IoU > 0.4，SatNav 要求独立确认且实际停点误差 ≤ 30 m。[固定样本](out/history_components_flash/landmark_progress/training-development/selection.json) · [原版配对](out/history_components_flash/landmark_progress/reference_development/scores-development.json) · [地标版配对](out/history_components_flash/landmark_progress/candidate_paired/scores-development.json)

| 开发集累计成功数 | AVDN /32 | SatNav /32 |
|---|---|---|
| 原关键帧检索 | 2 → 2 → 2 → 3 → 3 | 14 → 14 → 14 → 14 → 14 |
| 加强为地标检索 | 2 → 2 → 3 → 4 → 4 | 14 → 15 → 15 → 15 → 15 |
| 仅在指令提供明确参照约束时加强检索 | 2 → 2 → 2 → 3 → 3 | 14 → 15 → 15 → 15 → 15 |

单开地标检索时，AVDN 有 13 条轨迹取得地标框，2 条取回早先相机，SatNav 分别为 15 条和 15 条。多阶段对齐分别出现在 1 条和 3 条轨迹。完整地标版相对基础导航分别净增 2 条和 1 条。条件版事先根据公开输入选定 7 条 AVDN 和 10 条 SatNav 启用增强检索，256 条组件轨迹均按选中的在线来源逐请求、逐动作精确重放。早期并行运行中有 3 条单开检索轨迹曾对共同输入分别采样，最终比较已统一所有共同前缀并核对回答。两种地标版单开时 AVDN 均持平，因此本轮结果限于开发集，另选的独立样本仍封存。[触发统计与开发判定](out/history_components_flash/landmark_progress/development-decision.json) · [条件版判定](out/history_components_flash/landmark_progress/conditional-paired/development-decision.json) · [共同前缀核对](out/history_components_flash/landmark_progress/common-prefix-audit.json)

另测试了 `lookahead_frontier`。出现尚未复核的终点提议时，如果缺少其他位姿的佐证，且指令要求继续穿行或检测器发现多个不同区域，模块保留原候选，沿最近实际行进方向额外观察半个视野，将新旧两张原图交回常规决策。每条路线至多前探一次，数值路线和已知射线继续遵循原控制器。开发集上，AVDN 有 30 条、SatNav 有 13 条实际完成前探和双图比较。相对地标版完整系统，AVDN 成功数 4→4（新成功 2 条、原成功转失败 2 条），SatNav 为 15→15（逐条成败相同）。4 条初次在线传输中断的路线均以原 ID 续跑并通过审计。此变体止于开发集。[可返回的历史候选与前探策略](navcore/history_course.py) · [预设检验](out/history_components_flash/landmark_progress/lookahead-development/design.json) · [逐条结果](out/history_components_flash/landmark_progress/lookahead-development/scores-development.json) · [执行审计与判定](out/history_components_flash/landmark_progress/lookahead-development/development-decision.json)

在这 32 条配对样本上，如果四次添加各新增至少一条成功路线，完整方法相对基础导航在每个数据集上都至少应净增 4 条。已测地标版的首尾差值为 AVDN 2 条、SatNav 1 条。固定这两个端点时，调整组件展示顺序也无法获得四步严格双涨。

### 可定位的历史地图与补充实验的控制器校验

在常规导航循环中，`map_retrieval` 把已观测的指令地标框投影到地面，根据指令顺序、实际位移和重复观测选出地标链。从链上及附近的相机中取至多两张历史主视图，与当前主视图和已交付的细节图拼成地图。地图朝向采用指令对应的起始航向，或 SatNav 已进入终段时的终段航向。查询携带每次观测的相机位置、入射位移、转角和地标来源。模型在定位、放弃或复核后继续探索时可以读取该地图，每条路线最多查询两个不同位置。[地图查询](navcore/history_route_map.py) · [地标链](navcore/history_route_map.py)

地图上的候选要完全落在已观测像素内，并能完整投回一张实际相机图。满足条件的来源有多张时优先采用地面分辨率最高的一张。目标候选随后进入原生近景复核，SatNav 继续执行物理停止动作。还单独测试了直接接受同次查询中用原相机坐标表达的修订框。两个版本共用相同的模型提示、投影、复核接口和请求上限。[初版冻结协议](out/history_components_flash/route_frame_memory/design.json) · [原图坐标版协议](out/history_components_flash/route_frame_memory/source_readout_diagnostic/design.json)

补充实验改为与 SatNav 正式入口相同的优先级，先采用明确的数值路线，再采用明确的末段射线，剩余情况才使用统计搜索先验。此前的训练开发集涉及 13/32 条同时带有两类引导的输入，新的训练确认集涉及 24/64 条。原主评测 100 条均已满足该优先级。旧的独立 32 条中有 9 条涉及此修正。重新执行后，五组 SatNav 成功总数仍为 11、12、12、11、11。基础导航有 3 条改对和 3 条改错，完整配置有 2 条改对和 2 条改错。历史开发集的旧计数应结合相应控制器版本读取。[控制器修正](out/history_components_flash/route_frame_memory/native-guidance-protocol.json) · [旧独立集重跑与逐轨迹重放校验](out/history_components_flash/route_frame_memory/verified_legacy_replication/scores-holdout.json)

配对执行器现在保存每条轨迹实际加载的源码路径和哈希，并与该策略的冻结快照逐文件核对。相同的模型设置、上下文和图像沿用共同请求前缀中的原始回答，动作分叉后的新输入由 Qwen 3.7 Flash 在线处理。评分在独立进程读取评测标注。[运行时校验](experiments/history_ablation.py) · [配对与准入判定](experiments/history_map_study.py)

本轮只评 AVDN 和 SatNav，决策和独立复核均使用 Qwen 3.7 Flash，目标证据模块固定开启。每格依次给出基础导航、加历史检索、加航迹纠偏、加空间复核记忆、加视点规划后的成功数。原开发集每套 32 条，预先锁定的训练确认集每套 64 条。AVDN 两组分别覆盖 29 和 54 张不同地图，组间地图无重叠。SatNav 两组轨迹无重叠，确认集四个难度等级各 16 条。各方法共享初始化，确认集有 5 条 AVDN 和 1 条 SatNav 使用了经过校验的格式恢复。[确认集清单](out/history_components_flash/route_frame_memory/confirmation/selection.json) · [模型响应来源](out/history_components_flash/route_frame_memory/response-origins.json)

| 历史检索版本 | AVDN 开发 /32 | SatNav 开发 /32 | AVDN 确认 /64 | SatNav 确认 /64 |
|---|---|---|---|---|
| 地标检索对照 | 2 → 2 → 3 → 4 → 4 | 10 → 11 → 11 → 11 → 12 | 15 → 15 → 15 → 15 → 15 | 27 → 28 → 28 → 27 → 27 |
| 在历史地图上指认并投回相机 | 2 → 2 → 4 → 4 → 4 | 10 → 11 → 11 → 11 → 12 | 15 → 15 → 17 → 17 → 16 | 27 → 27 → 27 → 26 → 26 |
| 同时接收原相机坐标 | 2 → 3 → 4 → 5 → 5 | 10 → 11 → 11 → 10 → 11 | 15 → 13 → 15 → 15 → 15 | 27 → 27 → 27 → 26 → 26 |

原图坐标版单开检索在原开发集两套数据各净增 1 条。在 64 条确认集，AVDN 有 53 条调用历史地图，13 次定位提议有效转入原相机复核，成功结果改对 1 条、改错 3 条。SatNav 分别为 46 条调用、18 次有效提议，改对和改错各 4 条。完整原图坐标版相对基础导航，AVDN 改对和改错各 2 条，SatNav 改对 3 条、改错 4 条。固定两端预测时，四个整数增量都严格为正，需要完整方法至少净增 4 条。两版地图按预设判据均止于训练确认集，新选的官方验证路线继续封存。[地图初版判定](out/history_components_flash/route_frame_memory/development-decision.json) · [原图坐标版逐条确认结果](out/history_components_flash/route_frame_memory/verified_readout_confirmation/scores-development.json) · [原图坐标版判定](out/history_components_flash/route_frame_memory/readout-development-decision.json)

在这 64 条 AVDN 中，加入航迹纠偏后有 19 条改变了实际位置或航向序列，13 条改变最终框，2 条由失败变成成功。在 64 条 SatNav 中，纠偏前后的实际航迹和最终框逐条相同。单开检索时，原图坐标版与只接收地图坐标版相比，在 AVDN 额外失去 2 条成功，在 SatNav 的逐条成败相同。原图坐标版两套确认集的 640 条策略轨迹合计 7,436 次逻辑请求，对应 3,715 个可追溯到成功服务回执的不同模型响应。[逐条分叉分析](out/history_components_flash/route_frame_memory/confirmation-error-analysis.json) · [回执来源审计](out/history_components_flash/route_frame_memory/response-origins.json)

另在原开发路线做了三项几何诊断。SatNav 的 19 条不确定路线中，15 条在两张真实相机图上获得位置相符的地标候选，4 条满足转弯前后两个图像方位约束并更新搜索中心，这 4 条中心误差都增大。按终段方位把已看到目标的历史相机投到可行停点区域，14 条可计算路线中有 2 条跨入 30 米阈值、3 条跨出。按同一地面位置匹配主图和细节图的 SAM3 候选，离线替换框的成功数在 AVDN 为 5→6，在 SatNav 为 10→9。这些是几何误差或假设替换的诊断，表格中的导航成功率全部来自完整循环。[转弯配准](out/history_components_flash/route_frame_memory/turn_survey/score.json) · [终段方位](out/history_components_flash/route_frame_memory/pose_diagnostic/score.json) · [跨尺度复查](out/history_components_flash/route_frame_memory/scale_diagnostic/score.json)

### 原图支持与可执行的历史纠偏（2026-12-01）

本轮历史消融使用 AVDN 和 SatNav 各 96 条开发轨迹，分为不重叠的 32 条和 64 条。两组均已用于分析和设计。主决策与独立复核均为 Qwen 3.7 Flash，目标证据模块固定为 `active`。AVDN 按 IoU > 0.4 计成功，SatNav 要求已视觉确认且实际停点误差 ≤ 30 m。精确相同的请求前缀共享原始模型回答，分歧后的请求在线执行。[实验方案](out/history_components_flash/observed_motion/design.json)

历史地图重定位要求至少两个有不同地面足迹的真实观测，使用目标检测与提议在地面的重合度，比较替换前后的原图支持。可执行纠偏在控制器允许的视点内估计尚未充分观察的目标区域。它依据实际访问过的相机和已复核区域计算每一候选视点的可见量，大于原定动作的 1.15 倍时才改动。SatNav 在进入不确定搜索区后可以改变实际的下一站。精确路线与射线路线沿用原控制器。空间复核记忆检索相同地面区域的历史裁剪与否决依据，最后一项规划新的观察位置或重新检查覆盖该区域的老相机。[检索实现](navcore/history_route_map.py) · [视点选择](navcore/history_search.py) · [SatNav 控制器](SatNav/navigation.py)

下表依次给出关闭历史、开启检索、加纠偏、加复核记忆、加视点规划的成功数。

| 开发集累计消融 | AVDN /32 | AVDN /64 | SatNav /32 | SatNav /64 |
|---|---|---|---|---|
| 原图支持与可执行纠偏 | 2 → 2 → 4 → 4 → 4 | 15 → 15 → 15 → 15 → 16 | 10 → 12 → 11 → 11 → 12 | 27 → 27 → 28 → 26 → 26 |
| 复核记忆改为按上次否决后的运动和新候选判断 | 2 → 2 → 4 → 4 → 4 | 15 → 15 → 15 → 15 → 15 | 10 → 12 → 11 → 12 → 12 | 27 → 27 → 28 → 27 → 26 |
| 用训练指令的距离和转角分布选择 SatNav 首个扫描视点，并使用上述复核记忆 | 2 → 2 → 4 → 4 → 4 | 15 → 15 → 15 → 15 → 15 | 10 → 12 → 12 → 13 → 13 | 27 → 27 → 26 → 25 → 24 |

第一行完整方法相对关闭历史，在 AVDN 改对 4 条、改错 1 条，在 SatNav 改对 7 条、改错 6 条。单独启闭新增视点选择时，AVDN 有 6 条改变航迹且成功结果全部持平，SatNav 有 22 条改变航迹，改对、改错各 1 条。第一行在 AVDN 的纠偏增益来自保留的几何纠偏。第二行和第三行使用限定在一次否决之后的运动证据，最多对同一任务追加两次比较。第三行的运动分布从无轨迹重叠的训练指令抽取，只在探索性对照中使用。[第一行配对结果](out/history_components_flash/observed_motion/pilot-decision.json) · [第二行配对结果](out/history_components_flash/observed_motion/within-episode/pilot-decision.json) · [第三行配对结果](out/history_components_flash/observed_motion/temporal/pilot-decision.json)

单开检索的 96 条 AVDN 轨迹中，有 75 条只出现一个主相机位姿。额外测试了把首条指令里的钟点方位绑定到起始相机的检索方法。42 条给出唯一钟点方向，其中 39 条的参考终点中心在该方向左右 45° 内。端到端运行中，6 条实际换用了另一处原图检测作为候选，独立视觉复核全部否决，AVDN 成功数保持 17/96。该方法在 SatNav 的 96 条模型请求序列均与原检索对照相同。另一个尺度诊断使用已观察的主图和真实复核裁剪，AVDN 在两组的假设换框净收益分别为 1 条与 0 条。[首帧方位诊断](out/history_components_flash/observed_motion/initial-bearing/score.json) · [端到端检索结果](out/history_components_flash/observed_motion/bearing/retrieval-decision.json) · [尺度诊断](out/history_components_flash/observed_motion/resolution-diagnostic/score.json)

### 关键帧检索、动作纠偏与前沿搜索

本轮累计消融使用 `transition_retrieval+action_conditioned_correction+frontier`。主决策和复核均使用 `qwen3.7-flash`，目标证据策略固定为 `active`。关键帧检索等待相机发生位移或出现未解决的复核，再根据指令地标、已观察范围和实际朝向取回历史视图。纠偏组件判断当前移动的用途，在允许主动探索的阶段才改选覆盖更好的视点。前沿搜索处理持续未解决的区域，在已见相机中寻找更完整的观察，或移动到既能保留待确认区域又能看到新地面的视点。[关键帧检索](navcore/history_route_map.py) · [动作纠偏](navcore/history_search.py) · [前沿搜索](navcore/history_search.py)

AVDN 和 SatNav 各有 96 条开发轨迹。依次关闭历史、加入检索、加入纠偏、加入前沿搜索，AVDN 成功数为 **17 → 18 → 19 → 21**，SatNav 为 **37 → 42 → 43 → 45**。最后一步在两个数据集上均改对 3 条、改错 1 条。实验还交叉测试了复核记忆与前沿搜索。复核记忆让模型重读同一区域的历史否决意见，并在重复复核时提供该区域的原图上下文。在纠偏基础上单加复核记忆，两个数据集分别成功 20 和 41 条，同时启用复核记忆与前沿搜索时分别成功 19 和 44 条。四种组合均采用同一批轨迹。[开发集交叉消融](out/intent_factor/result.json) · [逐轨迹配对实验](experiments/history_factorial.py)

另一个复核记忆版本从上次针对同一区域的否决时刻开始计算位移，只给含空间参照关系或先后顺序的目标描述附加历史环境裁剪。在检索和纠偏基础上加入该版本，AVDN 从 19 到 20，SatNav 从 43 到 44。继而加入前沿搜索，AVDN 保持 20，SatNav 到 45。这项比较使用同一开发集。独立验证的配置由此前登记的交叉消融选择规则决定。[复核条件](navcore/history_search.py) · [补充消融](out/intent_dispute/result.json) · [独立验证配置](out/intent_validation/design.json)

独立验证使用 AVDN `val_unseen` 的 32 条指令及 SatNav 的 32 条验证航线，SatNav 的 `val_seen` 和 `val_unseen` 各占 16 条。AVDN 地图及 SatNav 航线与开发集均无重叠。相同的四档配置在 AVDN 上成功 **4 → 5 → 5 → 4** 条，在 SatNav 上成功 **15 → 13 → 13 → 13** 条。完整方法相对基础组在 AVDN 改对 2 条、改错 2 条，在 SatNav 改对 1 条、改错 3 条。SatNav 的三条损失发生在启用检索时，涉及两条有射线方向约束的任务和一条有明确航线的任务。新增成功的一条使用搜索先验。两个数据集均未在独立验证中复现开发集的逐级提升。256 条运行均通过逐请求和轨迹审计。[独立验证结果](out/intent_validation/result.json) · [逐条评分](out/intent_validation/scores-holdout.json)

#### 航线阶段与地标检索时机

为检验飞行途中提前查询地标的影响，`route_phase_retrieval` 给地标查询增加了一个启动条件。若指令给出数值终点，须等终点投影落入当前相机的有效像素。若指令只给出最后一段的方向，则等控制器实际走完已知航段。启动后沿用原有检索、动作纠偏和前沿搜索。开发集 37 条有明确航线或最终方向约束的 SatNav 任务中，22 条实际推迟过查询。其余 59 条 SatNav 任务和全部 96 条 AVDN 任务，在对应新旧配置下的模型请求与回答、执行轨迹以及最终定位均一致。[地标查询实现](navcore/history_route_map.py) · [实验设计](out/phase_dev/design.json)

关闭历史、加入检索、再加入纠偏、最后加入前沿搜索，四档在开发集的成功数依次为 AVDN **17 → 18 → 19 → 21**、SatNav **37 → 42 → 43 → 43**，分母均为 96。SatNav 最后一档改对 2 条、改错 2 条，原检索时机下的完整配置则成功 45 条。按事先登记的选择规则，扩大验证使用原检索时机。[开发集配对与逐轨迹检查](out/phase_dev/result.json)

开发集还检验了指令要求“越过道路后再定位”时能否用历史相机识别过早提出的候选。在 96 条 AVDN 任务中，15 条给出跨越指令，4 条能从已交付视图配准出连续的横向带状区域，0 条具有足够证据判定候选位于跨越之前。96 条 SatNav 指令中没有匹配条件的任务。这项几何诊断单独报告。[几何诊断与触发次数](out/passage_probe/result.json)

#### 扩大配对验证

在查看本轮开发结果前锁定了另两组各 96 条任务。AVDN 每张地图取一条指令，94 张来自 `val_seen`，2 张来自 `val_unseen`。SatNav 每条航线取一条指令，两个验证划分各 48 条，跨划分的四档难度各 24 条。两组均排除了此前实验用过的 AVDN 地图或 SatNav 航线。主决策与复核均使用 `qwen3.7-flash`，在线目标证据策略固定为 `active`。AVDN 按 IoU > 0.4 判定，SatNav 要求已确认目标且实际停点距标注不超过 30 m。[样本清单](out/phase_cohort/selection.json) · [锁定配置](out/phase_val/design.json)

| 数据集 | 关闭历史 | 加关键帧检索 | 再加动作纠偏 | 再加前沿搜索 | 完整配置相对关闭历史 |
| --- | ---: | ---: | ---: | ---: | --- |
| AVDN，96 条 | 20 | 21 | 22 | 24 | 改对 5 条，改错 1 条，+4.17 个百分点 |
| SatNav，96 条 | 30 | 31 | 30 | 33 | 改对 7 条，改错 4 条，+3.13 个百分点 |

AVDN 三次增量在这批样本上均为正。SatNav 的纠偏在 Auckland 的一条指令上改选了探索视点。原策略确认目标并停在距标注 10.4 m 处，改选后耗尽步数，停点误差为 70.6 m。SatNav 加入前沿搜索后另有 4 条改对、1 条改错。完整方法在两组均有净收益，SatNav 的结果未达到逐组件递增。768 条轨迹通过请求和执行记录核验。各组只有在完整历史、提示、图像和模型参数一致时才复用已有回答，首次分歧后的新请求在线完成。[配对结果](out/phase_val/result.json) · [逐条评分](out/phase_val/scores-holdout.json) · [核验记录](out/phase_val/audit-holdout.json)

#### 项目标准集上的同版本消融

在上述 96 条独立验证的结果揭晓前，另行锁定相同的四档配置，覆盖 AVDN `test_unseen_full` 的全部 432 条和项目 SatNav 标准集的全部 100 条。项目标准集在此前研究中已有使用。四档均使用同一份代码快照，关闭历史的逐条成败与归档基线完全一致。[运行配置](out/flash_standard/design.json) · [完整结果](out/flash_standard/result.json)

| 数据集 | 关闭历史 | 加关键帧检索 | 再加动作纠偏 | 再加前沿搜索 | 完整配置相对关闭历史 |
| --- | ---: | ---: | ---: | ---: | --- |
| AVDN，432 条 | 81 | 89 | 94 | 90 | 18.75% → 20.83%，改对 16 条，改错 7 条 |
| SatNav，100 条 | 39 | 42 | 40 | 45 | 39% → 45%，改对 8 条，改错 2 条 |

对照此前归档的完整记忆版本，AVDN 从 94/432 变为 90/432，下降 0.93 个百分点。SatNav 从 44/100 变为 45/100，上升 1 个百分点。四档共 2,128 条轨迹通过核验，已核验轨迹包含 5,750 次新在线回答和 14,248 次完全匹配的前缀复用。[逐条评分](out/flash_standard/scores.json) · [核验记录](out/flash_standard/audit.json)

对标准集的事后轨迹分析显示，AVDN 有 94 条任务实际执行了前沿移动，其首次前沿移动均替换了模型提出的目标定位。此前局部复核中有不确定区域的 26 条改对 3 条、改错 1 条，其余 68 条改对 2 条、改错 8 条。SatNav 加入纠偏后，成功状态发生变化的四条均改选过扫描视点，其中改对 1 条、改错 3 条。两组数据支持将“是否覆盖当前定位提议”和“是否改选扫描视点”分别作为后续需验证的决策问题。[干预统计及对应样本](out/flash_standard/interventions.json)

#### 先保留原视点与原候选的历史消融

本轮把历史模块分成关键帧检索、动作纠偏和前沿搜索三个累加组件。关键帧检索沿用上轮配置。纠偏保留了自由探索时的位姿修正。在 SatNav 的不确定搜索区，相机先实际拍到原定的第一个扫描视点，再用已观察相机的可见范围折减地面网格的目标概率质量。对原路线估计和按转角校准的路线估计分别积分，只有两个估计下的可见质量均达到原定下一站的水平、合计增益超过 15% 时，才在可达范围内插入一个补充视点。原定第二站仍在扫描序列中。[扫描计算](SatNav/sector_search.py) · [移动执行](SatNav/navigation.py)

前沿搜索利用已访问范围和未解决的复核记录选择历史相机或新视点。若搜索会覆盖本轮有效的最终定位提议，先把原提议送入正常的独立视觉复核。下一轮仍在同一位姿、仍提议同一区域、前次复核未确认且期间没有新放大图或候选比较时，才允许搜索替换这次重复提议。模型最终确认目标和数据集判定成功沿用原协议。[候选与复核的空间匹配](navcore/history_search.py) · [预登记的模型、对照与判定规则](out/retain_dev/design.json)

在 AVDN 和 SatNav 各 96 条开发轨迹上，主决策与复核均为 `qwen3.7-flash`，目标证据固定为 `active`。

| 开发集 | 关闭历史 | 加关键帧检索 | 加动作纠偏 | 加前沿搜索 | 最后一步配对变化 |
| --- | ---: | ---: | ---: | ---: | --- |
| AVDN，96 条 | 17 | 18 | 19 | 18 | 改对 0 条，改错 1 条 |
| SatNav，96 条 | 37 | 42 | 43 | 46 | 改对 3 条，改错 0 条 |

开发集交叉启闭两项改动时，单独更换扫描策略后保留旧前沿搜索，完整配置得到 AVDN 21/96、SatNav 45/96。单独更换候选复核顺序后使用旧扫描，两集分别为 18/96、46/96。两项同时更换后的分数也为 18/96、46/96。检查实际送给复核模型的全部图像，AVDN 受保护的 35 次复核中有 24 次与前一轮同一区域复核的图像哈希完全相同，其中 1 次改判确认，该任务未成功。SatNav 有 12/14 次图像完全相同，其中 1 次改判确认并成功停靠。[开发集配对与交叉消融](out/retain_dev/result.json) · [逐次复核图像核验](out/retain_dev/repeated-reviews.json)

同一预登记配置在项目标准集上得到下列结果。AVDN 按最终区域 IoU > 0.4 计成功，SatNav 要求已视觉确认且实际停点误差 ≤ 30 m。

| 标准集 | 关闭历史 | 加关键帧检索 | 加动作纠偏 | 加前沿搜索 | 完整配置相对关闭历史 |
| --- | ---: | ---: | ---: | ---: | --- |
| AVDN `test_unseen_full`，432 条 | 81 | 89 | 94 | 90 | 18.75% → 20.83%，改对 15 条，改错 6 条 |
| SatNav，100 条 | 39 | 42 | 41 | 46 | 39% → 46%，改对 8 条，改错 1 条 |

AVDN 的前沿搜索在 95 条任务中保留过原候选，共完成 186 次对应的原生复核。该组相对仅开检索与纠偏改对 3 条、改错 7 条，其余 337 条成败持平。SatNav 的纠偏在 7 条任务中实际插入补充视点，改错 1 条，其余 93 条成败持平。随后加入前沿搜索，有 5 条由失败转为成功。与上一版完整配置逐条比较，AVDN 改对、改错各 4 条，成功数维持 90，低于更早完整版本的 94。SatNav 改对 2 条、改错 1 条，从 45 到 46。按预登记规则，本版保留为实验配置，新选定的两组各 96 条验证样本继续封存。[标准集配对与干预统计](out/retain_std/result.json) · [逐条得分](out/retain_std/scores.json)

加入前沿搜索之前，AVDN 标准集有 267 条任务确认了最终区域但 IoU 未达到门槛，其中 158 条在首轮即结束。这些首轮错误发生在前沿搜索要求的历史复核条件形成之前。另有 71 条全程未确认目标，结束时仍有一个导航轮次和两次模型请求余量的仅有 10 条。SatNav 有 36 条任务确认后实际停点误差超过 30 m，另有 23 条未确认，其中 9 条留有上述余量。[标准集终止状态与介入机会](out/retain_std/outcomes-before-frontier.json) · [开发集同口径统计](out/retain_dev/outcomes-before-frontier.json)

标准集四档共 2,128 条轨迹。19,952 次逻辑模型请求中，1,104 次收到新的在线回答，18,848 次复用了完整前缀、图像及模型设置一致的历史回答。审计还覆盖两档先前完成的对照。[请求与运行代码核验](out/retain_std/audit.json) · [实验入口](experiments/retained_history_study.py)

#### 基于起点方位的双视图检查与未查分支的恢复

在自由探索中，若第一条操作指令给出唯一钟点方位，算法把方位绑定到起始相机。仍在起点附近时，若拟议目标的整个地面框都在方向线的后半平面，算法暂存原提议，在可达相机中选择能看到最多前向未查地面的视点。抵达后，主模型同时查看真实新图与保存的旧图，可以在任一原相机提交候选。具有显式航线控制器的任务沿用先复核候选的前沿搜索。另一组件在常规决策、目标补充取证与关键帧回看都没有给出最终目标，且策略主动放弃时，利用剩余轮次继续搜索。每次恢复先消耗一轮进行真实移动，再从新相机执行常规决策与复核。步数与请求上限沿用原协议。[观察选择与分支恢复](navcore/history_course.py) · [公开路线控制器](SatNav/navigation.py)

第一组实验把常规自由移动纠偏与分支恢复合在一档，再加入双视图检查或受控路线的前沿搜索。开发集每套 96 条，AVDN 为 17 → 18 → 20 → 20，SatNav 为 37 → 42 → 44 → 46。8 条 AVDN 真正执行了方位检查，5 条把此前未被完整覆盖的真值区域完整引入了新相机，这 8 条的最终定位均未达门槛。另行加入起点与新视点配准的地图，在图上标出初始方向线及左右各一个钟点的方向边界，成功数维持 20/96 与 46/96。该读图变体止于开发集。[配对结果](out/course_dev/result.json) · [事后视野覆盖诊断](out/course_dev/course-coverage.json) · [配准地图对照](out/course_map_dev/result.json)

上述第一组预登记配置在标准集上的结果如下。AVDN 触发方位比较的 41 条改对 6 条、改错 2 条，另外 391 条的定位和航迹逐条相同。SatNav 的最后一步改对 6 条、改错 0 条。与上一版完整配置相比，AVDN 从 90 到 98，改对 13 条、改错 5 条，SatNav 从 46 到 49，改对 3 条、改错 0 条。四档 2,128 条轨迹共计 20,393 次逻辑模型请求，包含 513 次新增在线回答与 19,880 次完全匹配的前缀复用。[标准集配对结果](out/course_std/result.json) · [上一版逐条对照](out/course_std/previous-full.json) · [运行审计](out/course_std/audit.json)

| 标准集 | 关闭历史 | 加关键帧 | 加动作纠偏与分支恢复 | 加方位比较或航线内前沿搜索 |
| --- | ---: | ---: | ---: | ---: |
| AVDN，432 条 | 81 | 89 | 94 | 98 |
| SatNav，100 条 | 39 | 42 | 43 | 49 |

按一次导航中的实际决策、复核和取证请求计数，以上四档 AVDN 平均每条分别使用 8.44、8.94、8.35、8.13 次模型请求，SatNav 分别为 12.24、14.95、15.78、14.67 次。两套数据集的完整配置相对关闭历史分别净增 17 与 10 条成功，配对的双侧精确 McNemar 检验分别为 0.0015 和 0.0063，各单步增量的显著性不同。标准集曾用于比较多个历史策略，这些检验未校正多重比较。[模型请求计数](out/course_std/audit.json) · [逐步精确检验](out/course_std/result.json)

一个 AVDN 例子要求先转向十点钟，以紫色屋顶为参照寻找停车场另一侧的建筑。起点提议的四角全部落在指令后方。移动后的相机有 68.9% 的视野覆盖新地面，下一轮双视图比较后提交的新定位把 IoU 从 0.000 提至 0.851。也有反例，一条先向十二点钟前进、随后右转的指令触发相同检查，实际多看了 58.4% 的新地面，最终 IoU 从 0.497 降至 0.000。新增可见面积只衡量观察带来的信息，能否认对实例仍取决于局部判别。[改对轨迹](out/course_std/transition_retrieval+branch_correction+course_frontier/AVDN/avdn-33f810958e672eac/trace.json) · [改错轨迹](out/course_std/transition_retrieval+branch_correction+course_frontier/AVDN/avdn-ee9184b51e27f249/trace.json)

另在预先封存的独立样本上按相同顺序运行四档。AVDN 取自 `val_seen` 的 96 张地图，每张一条。SatNav 在 `val_seen`、`val_unseen` 各取 48 条不同航线，四档难度各 24 条。SatNav 有一条公开指令明示到画面中右部时停止，初始化把同一方位填入了转向字段。依据该句将其还原到停止字段，保留原始模型回答，四档共用修正后的同一输入。[锁定样本](out/retain_cohort/selection.json) · [公开输入解析记录](out/retain_cohort/initialization/satnav-val_unseen-Rotterdam-1-1284/plan-format-recovery.json)

| 独立主消融 | 关闭历史 | 加关键帧 | 加纠偏与分支恢复 | 加主动视点检查 | 完整配置较关闭历史 |
| --- | ---: | ---: | ---: | ---: | --- |
| AVDN，96 条 | 24 | 24 | 24 | 26 | 改对 3 条、改错 1 条，净增 2.08 个百分点 |
| SatNav，96 条 | 37 | 35 | 38 | 40 | 改对 9 条、改错 6 条，净增 3.13 个百分点 |

AVDN 的前两个增量各改对、改错 1 条，保持持平。SatNav 的关键帧检索改对 5 条、改错 7 条，纠偏与分支恢复改对 3 条、改错 0 条。最后的主动视点检查在两套数据上均改对 2 条、改错 0 条。独立组 768 条完整轨迹有 4,006 次新在线回答，4,620 次精确前缀复用。最初出现 HTTP 400 的 10 条均保留错误记录并完成重新运行，评分只读取核验通过的轨迹。[逐步配对](out/course_val/result.json) · [逐条得分](out/course_val/scores-holdout.json) · [运行审计](out/course_val/audit-holdout.json)

为单独测量常规导航纠偏与恢复搜索的贡献，另做两项开关的交叉消融。常规纠偏依据当前控制器，在自由飞行时使用轨迹偏差及钟点方位冲突，在受航线约束时使用已复核区域选取下一观测。恢复搜索只读取主动放弃时留下的历史和未消耗的轮次。四种组合均保留关键帧检索。完整组合须逐条复现上一实验的模型请求、回答、实际航迹和最终输出。该分解参考了已知开发结果，并在读取本轮标准集成绩与新样本结果前登记。两项单开结果和逆序比较同时公布。[交叉消融预登记](out/course_factor_dev/design.json)

| 交叉消融 | 关闭历史 | 仅关键帧 | 关键帧加常规纠偏 | 关键帧加恢复搜索 | 两项同时启用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVDN，96 条 | 17 | 18 | 19 | 19 | 20 |
| SatNav，96 条 | 37 | 42 | 45 | 44 | 46 |
| AVDN 标准集，432 条 | 81 | 89 | 98 | 89 | 98 |
| SatNav 标准集，100 条 | 39 | 42 | 47 | 43 | 49 |

开发集按运行顺序先加常规纠偏，再加恢复搜索。AVDN 两步均改对 1 条、改错 0 条，SatNav 分别改对 3 条、1 条，均改错 0 条。从只开恢复搜索反向加入常规纠偏，两个数据集分别净增 1 条、2 条。封存的独立检验集各有 32 条，来自官方训练划分。每张 AVDN 地图及每条 SatNav 航线均只取一条，并排除开发集、此前各轮检验和官方评测地图或航线。SatNav 四个难度各 8 条。[开发集全因子结果](out/course_factor_dev/result.json) · [独立样本清单](out/course_factor_cohort/selection.json)

在标准集上，单开常规纠偏较关键帧检索在 AVDN 改对 13 条、改错 4 条，在 SatNav 改对 5 条、改错 0 条。继而开启恢复搜索对 AVDN 的逐条成败无影响，在 SatNav 额外改对 2 条。两个数据集在两种开关拆分下的完整配置逐条复现了同一条航迹和同一组模型请求、回答与最终结果。[标准集交叉结果](out/course_factor_std/result.json) · [核验实现](experiments/course_factors.py)

交叉消融在另行封存的各 32 条训练划分路线完成 320 条轨迹。按上表五列顺序，AVDN 为 5、6、6、6、6，SatNav 为 12、10、11、10、11。SatNav 检索改对 3 条、改错 5 条。后面 5 条有 3 条耗尽步数、1 条主动放弃、1 条确认后实际停点超距。常规纠偏使成功数回升 1 条。放弃后恢复搜索在 AVDN 触发 1 条、SatNav 触发 3 条，两者最终成败均持平。这组独立样本没有复现逐组件上升。[独立交叉消融](out/course_factor_val/result.json) · [逐条得分](out/course_factor_val/scores-holdout.json) · [运行审计](out/course_factor_val/audit-holdout.json)

## 历史空间记忆（2026-11-26）

AVDN、CityNav 和 SatNav 共用 [navcore/history.py](navcore/history.py) 的关键帧检索与航向纠偏策略，地图渲染位于 [navcore/mosaic.py](navcore/views.py)。三个数据集保留各自的动作协议、候选复核和停止条件。以下步骤均以当前任务的已交付视图、公开指令和实际轨迹为输入。

1. **写入观测。** 每次访问记录视野的地面多边形、中心、航向、可见的已确认地标以及检测和复核产生的词项。按几何位姿合并连续重复渲染，保留中途离开后又返回的访问，以识别重复路线。
2. **检索关键帧。** 以当前阶段地标，或最终目标加最后一轮对话为查询。在两张照片的预算下，逐次选择边际收益最大的单帧或相邻转向帧对。收益包含新增地面覆盖、尚未覆盖的指令词、共享地标和距离。当前后视野显著重叠时优先保留前一视角，已有证据支持的地标转向帧对可优先入选。
3. **对齐几何。** 将选定观测与沿途覆盖增量较大的视图拼成北向地图，按视图有效像素掩码投影。附图保留检索照片的原始朝向，编号对应访问位置、入射转角和位移。复合图只供阅读。工具动作和目标框仍引用真实相机或工具视图。
4. **按动作纠偏。** 决策模型先给出原动作。准备放弃、最后一步仍计划移动、重复已走过的有向边、本轮连续两次移动失败后仍提出无效位移，均可触发复议。连续两个位置向同侧偏离指令航段超过 0.15 个视野高度，且拟议动作会维持或放大误差时，提供朝前且回归路线的限幅位移。在缺少航段约束且近期反复发生无效动作或复核失败时，搜索过去观测位置附近有新增覆盖的分支，同时给出回退途经点与后续查看点。若本轮接连给出越界移动，复议后仍无合法动作，可执行经过边界检查的几何建议。单次建议最多移动 0.45 个视野高度。每轮至多复议一次，与复核共享原请求总数上限。

单帧与帧对共用贪心分数 `(新增覆盖 + 2 × 新匹配词比例 + 0.5 × 含地标 + 2 × 共享地标的转向 + 0.15 × 邻近度) / 帧数`。新增面积除以当前有效视野面积，邻近度按 `1 / (1 + 距离 / 视野高度)` 计算。组成转向帧对需要时间相邻且航向差至少 25°。这些权重在配对验证与全量评测中固定。

运行入口为 `python -m navcore avdn run`、`python -m navcore citynav run` 和 `python -m SatNav.cli run`。在原先的数据集参数上添加 `--history-policy keyframe --decision-model qwen3.7-plus --model qwen3.7-flash`。用 `--history-policy off` 可运行对照。在线服务的密钥通过进程环境变量 `DASHSCOPE_API_KEY` 提供。

[配对实验脚本](experiments/keyframe_history.py) 从本地历史归档读取经过初始化的公开输入，以固定种子对 episode ID 排序。两组使用相同的 JPEG 90、4:4:4 图像编码和工具服务。只在提示词、图像、模型设置及此前全部请求一致时复用同一回答，首次分歧后在线运行。AVDN 和 CityNav 每条轨迹最多 12 轮、48 次模型请求，SatNav 为 18 轮、72 次。归档评测标签仅参与事后评分。

```powershell
python experiments/keyframe_history.py run --base current --start 40 --count 32 --out out/keyframe_history/reproduction
python experiments/keyframe_history.py report --out out/keyframe_history/reproduction
python experiments/keyframe_retrieval.py --out out/keyframe_history/retrieval.json
python -m unittest experiments.test_keyframe_history
```

### 全量配对结果

主实验共 1,032 条，决策使用 Qwen 3.7 Plus，复核使用 Qwen 3.7 Flash。配对双方使用同一条公开输入、相同工具和调用次数上限。在 5 条 CityNav 轨迹中，基线遇到过已记录的服务错误。审计将相同错误回放给双方，并逐项验证基线的最终预测、停点和请求数。最终报告中，三个数据集在历史模块首次介入之前的非历史请求分歧均为零。[逐轨迹配对记录](out/keyframe_history/full_1032/matched_results.json)

在带本地归档的工作区，用 `--base current --start 0 --count 500` 可覆盖三套数据集。实验脚本连接本机的 SAM3（8765）和 Grounding DINO（8766）。

| 数据集与判据 | 样本数 | 历史关闭 | 历史开启 | 改对 / 改错 |
|---|---:|---:|---:|---:|
| AVDN，目标框 IoU > 0.4 | 432 | 97 | 97 | 1 / 1 |
| CityNav，预测目标中心距真值 ≤ 20 m | 500 | 144 | 145 | 1 / 0 |
| CityNav，实际停点距真值 ≤ 20 m | 500 | 131 | 134 | 3 / 0 |
| SatNav，确认目标且实际停点距真值 ≤ 30 m | 100 | 45 | 45 | 0 / 0 |

历史模块在 AVDN、CityNav、SatNav 上分别介入 26、26、5 条。三套数据合计的逻辑模型请求数从 10,744 增至 10,805。几何修复在 AVDN 实际执行 5 次，在 CityNav 执行 7 次。一条 AVDN 轨迹连续给出越界行动后，沿已观察分支回退 0.45 个视野高度，最终 IoU 从 0 升至 0.435。另一条的 IoU 从 0.416 降至 0.304，因此严格阈值上有得有失。[前一案例的真实关键帧地图](out/keyframe_history/full_1032/AVDN/keyframe/avdn-a92b89f4f6f7688e/keyframe_maps/keyframes-004.sheet.png)

四条 CityNav 轨迹的公开目录含 136 或 190 个地标，两组均在第一次模型请求前触发价格档位的输入量检查，主表把这四条计入分母。单独将相同地标值和候选关系编码为可还原的表格后，四条均完成，两组各定位成功 1 条，实际到达均为 0 条。[大目录复测](out/keyframe_history/catalog_tables4/results.json)

归档的 AVDN `UnifiedHistoryAgent` 和 SatNav `direct_map` 底座也在相同的两款 3.7 模型下完成全量复测。叠加关键帧模块后，AVDN 的 IoU > 0.4 成功数为 90→91，SatNav 为 45→45。历史归档中 AVDN 的成功数为 91/432，CityNav 的定位和实际停点为 149/500 和 97/500，SatNav 为 51/100。这些归档使用过 3.8 系列复核模型，CityNav 的决策模型也不同。[归档底座配对记录](out/keyframe_history/full_strong_avdn_sat/results.json)

全量报告包含开发样本。同一排序中，开发集和单独保留的验证集各取每个数据集 32 条。在独立验证集上，三个主指标均持平，历史模块只在 1 条 SatNav 轨迹中介入。另对 1,032 条归档轨迹做离线消融，选两帧时，最近两帧与本方法对仅在历史中出现的目标点的召回依次为 AVDN 16/24 与 21/24、CityNav 17/18 与 15/18、SatNav 5/5 与 5/5。该诊断度量视野覆盖，目标确认仍由在线配对实验检验。[开发集](out/keyframe_history/guarded_dev32/results.json) · [独立验证集](out/keyframe_history/guarded_holdout32/results.json) · [检索消融](out/keyframe_history/retrieval_final.json)

## 导航循环中的目标证据模块（2026-11-29）

三个数据集运行完整方法时使用 `--history-policy keyframe --target-evidence active`。常规决策读取当前相机图像和检测结果，可以放大、提交候选或继续探索。确认目标始终需要数据集适配器调用独立复核。

1. **在当前视角比较地面实例。** 模块按地面足迹 IoU ≥ 0.42 归并目标提议。放大图上的检测框投影回原相机，同一位姿重复检测只计算一次。历史视角用于给当前可见的实例提供佐证。候选权重综合检测置信度、具名地标距离、既往否决、独立位姿、来源数量和指令颜色。
2. **由导航动作决定是否深入取证。** 导航模型查看原始观测和检测结果，可以移动、放大或直接提框复核。普通首次 Zoom 返回原放大图，并记下所检查区域的地面范围。后续 Zoom 的范围与过去一次检查都覆盖至少两个相同候选中心，或当前多个候选中包含独立复核判为“不确定”的同一实例时，模块才生成对照裁剪。与待查实例的匹配也采用地面 IoU ≥ 0.42。不同阶段的检查区域按目标和航段区分。
3. **把对照结果交还本轮决策。** 对初排前 20 个候选按权重及可见外观差异做贪心选择，最多取四个，再按原图位置编号。该次 Zoom 同时返回原放大图和对照图。外观分组相同时用 4.5 倍框尺度保留周边参照，分组不同时用 1.45 倍比较细节。对照图只供阅读，候选框来自相机坐标。独立复核读取原始画面和待核实框的局部图，确认、修正或否决该框。SatNav 多航段的增强比较只在最终目标阶段介入。

`terminal` 用于复现 11 月 27 日的策略，执行原常规感知、放大、复核和末端取证。`active` 增加上述循环内按请求比较。`off` 用于基础导航对照。

两组均开启关键帧历史，使用 Qwen 3.7 Plus 做导航决策、Qwen 3.7 Flash 做独立复核。11 月 27 日的在线基线有 1,031 条可核验轨迹，另 1 条 CityNav 缺少有效的基线记录。逐请求比对时，1,016 条的模型输入、轨迹、最终预测和停点完全一致。其余 15 条从首次输入分歧起实时执行到终止，共发出 239 次模型请求。[逐条评分](out/in_loop_evidence_20261129/v3/episode-scores.json)

| 数据集与主判据 | 原策略 | 循环内取证 | 由失败变成功 / 由成功变失败 |
|---|---:|---:|---:|
| AVDN，目标框 IoU > 0.4 | 99/432（22.92%） | 100/432（23.15%） | 1 / 0 |
| CityNav，提交目标中心误差 ≤ 20 m | 157/499（31.46%） | 157/499（31.46%） | 0 / 0 |
| SatNav，确认目标且实际停点误差 ≤ 30 m | 47/100（47.00%） | 47/100（47.00%） | 0 / 0 |

13 条 AVDN 和 2 条 CityNav 在常规导航中触发了多候选对照，分别生成 47 和 8 批对照裁剪。改善的 AVDN 样本在独立复核给出“不确定”后比较了 3 个候选，最终框 IoU 从 0.20112 升至 0.41997。SatNav 的这 100 条轨迹均未触发额外对照。[当轮对照图](out/in_loop_evidence_20261129/v3/paired/episodes/AVDN/avdn-e13a12c19a12fb31/evidence/r02-zoom1-comparison.png) · [样本评分](out/in_loop_evidence_20261129/v3/changed-avdn-example.json) · [汇总](out/in_loop_evidence_20261129/v3/results.json)

另外用预先固定的 ID 哈希各选 32 条，从原始起点全程调用在线模型和本地 GPU 感知工具，共 1,071 次模型请求。下表的历史列和本次列来自两次独立采样。同日对照逐步执行原策略，逐项核对模型输入。这 96 条均未触发额外对照图，两种策略的完整输入、轨迹和成败逐条一致。[样本清单](out/in_loop_evidence_20261129/v3/fresh/protocol.json) · [同日对照](out/in_loop_evidence_20261129/v3/fresh-control-replay.json)

| 数据集 | 同批 ID 的 11 月 27 日在线结果 | 同日原策略 | 本次从起点在线 |
|---|---:|---:|---:|
| AVDN | 9/32 | 8/32 | 8/32 |
| CityNav | 7/32 | 12/32 | 12/32 |
| SatNav | 14/32 | 15/32 | 15/32 |

再把主实验中实际触发对照的 15 条全部从起点在线重跑，并补跑原基线缺失的那条 CityNav。16 条均使用新的决策和感知结果，同日原策略在 4 条输入出现分歧的轨迹上另行在线运行。13 条 AVDN 为 0→1，2 条 CityNav 为 1→1。再次改善的是同一条 AVDN，从起点重跑时原策略框 IoU 为 0.29358，新策略为 0.41997。补跑的 CityNav 两组都提交了距真值 38.34 m 的目标点。补齐后完整 500 条 CityNav 的成功数为 157→157（31.40%），三套数据集共覆盖 1,032 个不同的输入。[从起点的定向复测](out/in_loop_evidence_20261129/v3/reinspection-check/results.json) · [完整输入统计](out/in_loop_evidence_20261129/v3/results.json)

开发时还试过将跨视角排序直接放入常规探索提示。499 条从起点全程在线、532 条逐请求一致回放的比较中，AVDN 为 99→98，CityNav 为 157→151，SatNav 为 47→47。第二版改为在首次多候选 Zoom 就展示对照图，全量配对持平，当天另取 96 条从起点在线并进行同响应对照，AVDN 有一条由成功变为失败。当前版将额外比较限定在重复检查或复核不确定后的局部取证。[探索时主动排序](out/in_loop_evidence_20261129/online-status.json) · [首次多候选 Zoom](out/in_loop_evidence_20261129/v2/results.json) · [重复检查或复核不确定](out/in_loop_evidence_20261129/v3)

### 2026-11-27 版的末端补充取证

11 月 27 日评测使用 `--history-policy keyframe --decision-model qwen3.7-plus --model qwen3.7-flash`。该版在原导航放弃、步数用尽或部分接口及复核失败，且尚无最终目标时启动一次补充取证。进入时至少需要三个剩余模型请求额度和一个本轮工具额度。SatNav 多航段任务还需处于最后一段。[共享算法](navcore/target_evidence.py) · [调用位置](navcore/navigation.py)

1. **建立跨视角候选。** 把已观察相机画面上的 SAM3、Grounding DINO 检测框和导航模型先前提出的目标框投影到地面，按足迹 IoU ≥ 0.42 归并，同一位姿的重复检测只计一个视角。以检测置信度、指令所提地标的距离、既有否决记录、独立视角和后端数量计算候选权重。候选不足时，可向当前可用的感知服务补查目标类别。
2. **选择值得放大的局部。** 对前 20 个候选提取掩码内的中位颜色（无可用掩码时取框内像素）和框宽高比。用指令指定的颜色更新权重，归一化为 `p_i`。每个候选对的权重为 `p_i × p_j × (1 + d/3)`，其中 `d` 是颜色、宽高比分组和位姿三项中不同的项数。每次选出自身概率与尚未覆盖的关联候选对权重之和最大的候选，最多从两幅原图取四个裁剪。没有候选时，在当前画面按新增有效像素、纹理和指令颜色选择互补区域供搜索。
3. **根据疑点选择尺度。** 模型从原图和编号局部图判断类别、外观、空间关系，每项输出支持、矛盾或未知，并注明可见依据。首轮没有明确领先者时，若还有额度，外观不清可用 1.45 倍框边长的紧裁剪，空间关系不清可扩大到 4.5 倍保留参照物。首轮报告格式错误时，该次机会用于修复格式。模型也可在原始画面中发现检测器漏掉的目标。
4. **提交与停止。** 候选必须获得类别支持，外观或关系至少一项获支持，且三项均无矛盾。重合候选去重后，第一名需领先第二名至少 0.18 分。通过筛选的框以原相机坐标提交给数据集原有的独立复核。SatNav 还需通过物理停止判据。每次触发仅提交一个候选。

### 2026-11-27 版末端取证的全量配对结果

历史策略两组均为 `keyframe`。逐条重走原导航，对照模型所见文本、图像哈希、模型设置、轨迹、记忆和停止位置，复用共同前缀的 10,858 次回答。新增分支实时调用模型和所需工具，全量 1,032 条均完成。开发集包含在总表内。[逐条评分与数据划分](out/target_evidence_20261127/v2/all-scores.json)

| 判据 | 证据关闭 | 证据开启 | 成功率变化 | 改对 / 改错 |
|---|---:|---:|---:|---:|
| AVDN，目标框 IoU > 0.4 | 97/432 | 97/432 | 22.5% → 22.5% | 0 / 0 |
| CityNav，预测目标中心误差 ≤ 20 m | 146/500 | 159/500 | 29.2% → 31.8% | 13 / 0 |
| CityNav，实际停点误差 ≤ 20 m | 134/500 | 134/500 | 26.8% → 26.8% | 0 / 0 |
| SatNav，确认目标且实际停点误差 ≤ 30 m | 45/100 | 47/100 | 45.0% → 47.0% | 2 / 0 |

CityNav 的旧主表含四条因目录过大而提前终止的轨迹。本实验两组均采用这四条已有的紧凑目录复测结果，定位均成功 1/4。其余 496 条的定位结果为 145→158，涵盖全部 13 条增益。AVDN、CityNav、SatNav 分别触发取证 67、167、13 次，共新增 476 次模型请求（+4.4%）和 254 次工具操作，每条均在原调用上限内。新增调用的接口错误数为零。[目录分组与调用统计](out/target_evidence_20261127/v2/all-scores.json)

在预留验证集（每个数据集 32 条）上，CityNav 定位为 8→9，SatNav 停止为 15→16，AVDN 和 CityNav 实际停点持平。同一批 ID 改用当日另一轮在线基线的轨迹，再实时运行新增分支，CityNav 定位为 9→11，SatNav 停止为 16→17，其余指标持平。[预留集](out/target_evidence_20261127/v2/holdout-scores.json) · [另一轮基线的配对](out/target_evidence_20261127/fresh/all-scores.json)

在开发集与预留集共 192 条上，另用相同判别提示、复核器与调用上限，只看当前相机置信度最高的四个检测框，漏检时用固定四宫格。该对照在三个数据集均未增加成功数。主动取证在相同样本上给 CityNav 定位增加 3 条，给 SatNav 停止增加 1 条。该对照同时改变了跨帧候选、排序和区域选择，只能检验三者的合计效果。[固定候选对照](out/target_evidence_20261127/fixed/all-scores.json)

AVDN 触发的 67 条中，有 43 条在交给模型的原相机视野内包含真值中心，但只有 4 条的首轮候选框达到严格 IoU。模型提交 17 条给独立复核，最终确认数为零。在开发集上将已有最终框向重合检测框移动也未增加成功数，实验保留原有复核框。CityNav 中，局部颜色与地标关系相结合可以区分相近的屋顶，为新增成功提供了实例。[候选覆盖诊断](out/target_evidence_20261127/v2/diagnostics.json) · [框调整探查](out/target_evidence_20261127/development_refinement_probe.json) · [CityNav 候选对照图](out/target_evidence_20261127/v2/CityNav/city-0ad44960e9813620-landmark_assisted/evidence/panels.png)

在保留历史归档及原始影像的工作区，从仓库根目录运行以下命令。在线运行使用本机 SAM3（8765）与 Grounding DINO（8766），模型密钥由 `DASHSCOPE_API_KEY` 提供。使用新的版本目录名可对新增分支重新采样。

```powershell
python out/target_evidence_20261127/prepare.py
python out/target_evidence_20261127/paired.py --version reproduction --partition all
python out/target_evidence_20261127/score.py reproduction all
python out/target_evidence_20261127/diagnostics.py reproduction
```

## 2026-10-23 在线 Agent 历史记录

当时的工作目录对应 [第 06 阶段：harness 重构版](out/06_harness_refactor/README.md)，已从 Jev 复核实验回退至加入 Jev 之前。该快照的 AVDN/CityNav 的 32 个 Python 文件与 `tests/refactor_online_compare/runtime_after` 一致。第 07 阶段已归档，第 08 阶段记录了 Jev 搜索证据工具设计。

[01–08 实验输出总索引](out/README.md) · [当前代码身份与哈希](out/current_code_version.json) · [下一版设计](out/08_jev_evidence_design/jev_evidence_design_20261023/plan.md)

本次代码快照包含当前在线包、`tests/nav_offline` 离线工具及配套回归测试。`out/`、数据集、权重和服务环境仅保存在本地；上面的实验报告链接需要本地归档。入口测试中的两项历史一致性检查还依赖 `out/agent_refactor_20261021/before_refactor.zip`。

旧 Jev 复核代码保存在本地分支 `codex/jev-review-archive-20261023`（提交 `b100fa589b77a1298a7077b94f26f3e343552154`），完整源码压缩包为 `out/07_jev_review/jev_review_archive_20261023/jev_review_code.zip`。恢复旧版时使用独立工作目录，避免覆盖当前版本。

下列链接对应当时的实验版本。当前运行方式见文首的统一入口。

- [AVDN 入口与输入说明](AVDN/README.md)
- [CityNav 入口与输入说明](CityNav/README.md)
- [离线准备与评测](tests/nav_offline/README.md)
- [重构与源码说明](out/agent_refactor_20261021/index.html)

历史实验保留在 `out/`，近期冻结运行时保留在各自 `tests/` 实验目录。下面是旧基线的历史说明，不作为当前 AVDN/CityNav 入口。

## Version status: preliminary harness exploration (2026-10-10)

This version records an initial exploration of a navigation harness. It does
not implement autonomous action or tool selection: navigation still follows
predefined search, candidate confirmation, memory, and movement policies.

The current exploration has lower navigation metrics than the SAM3 version
in the experiments conducted so far. It is an experimental checkpoint, not
an improved baseline; this checkpoint does not establish autonomous navigation
or a performance gain. No new online evaluation was run for this publication.

`andh_core` contains the current multi-candidate exploration and does not call
SAM3 during navigation. `andn_core` preserves the modular SAM3 baseline and
optional experiments for comparison. The historical SAM3 baseline remains
available at commit `57b9ecb`.

Offline regression tests and fixed-response replay validate implementation
consistency, not online navigation quality or autonomous behavior.

## Current Search/Confirmation entry point

Run the modular navigation pipeline in the existing navigation environment:

```powershell
python PSC-AVDN/script/andh_core/runner.py --qwen-model qwen3-vl-plus
```

`runner.py` owns `main()`, data loading, stage orchestration, and evaluation.
It reads existing Parse CSV outputs and does not load files from `ANDH-Full/`.
The `andh_core` pipeline is multi-candidate Search followed by candidate
Confirmation. It does not require a SAM3 service or a mode-selection flag.
The default output is `out/andh_core/current`, separate from historical baselines.
The old Search/Confirmation entry point remains a redirect to this current pipeline.
There is no `andh_core/__main__.py`. See
[andh_core/README.md](PSC-AVDN/script/andh_core/README.md) for current options,
dependencies, and offline regression checks. The baseline notes below describe
earlier experiment interfaces.

## Original SAM3 baseline in a modular layout

`andn_core` is a separate, mechanically reorganized copy of the original SAM3
baseline from commit `57b9ecb`. Existing `andh_core` files are unchanged. It retains
the baseline Parse, Search/Confirmation prompts, SAM3 Image 5, position updates,
and fallback policy. The default output is isolated under `out/andn_core/`.

```powershell
conda run --no-capture-output -n 2DNav python PSC-AVDN/script/andn_core/runner.py `
  --anno-dir datasets/sample2 --dataset-dir datasets/sample2 `
  --results-csv out/01_parse_only/parse/preds_out_Parse_test_unseen_full/parsing_results_full.csv `
  --out-dir out/andn_core/sample2_sam3
```

Start its SAM3 service separately with `python -m andn_core.tools.grounding.service`
in the SAM3 environment and `PSC-AVDN/script` on `PYTHONPATH`. See
[andn_core/README.md](PSC-AVDN/script/andn_core/README.md) for setup and offline
equivalence verification. This baseline does not introduce autonomous tool calls.

## PSC-AVDN baseline with optional SAM3 grounding

The historical baseline follows the PSC-AVDN Parse/Search/Confirmation inference layout
described in the authors' repository and paper. These notes describe that archived
experiment, not the current `andh_core` runner. SAM3 is a loopback service so the navigation
environment (Python 3.9/Torch 1.11) does not import the newer visual-model
stack.

SAM3 implementation lives in `andh_core/tools/grounding/`. The old
`visual_grounding` imports and service command remain compatibility redirects.
Start the service from the repository root in a dedicated visual environment:

```powershell
$env:PYTHONPATH = "$PWD/PSC-AVDN/script"
conda run --no-capture-output -n sam3 python -m andh_core.tools.grounding.service `
  --sam3-checkpoint E:/Levir/Graduation_Project/sam3/sam3.pt
```

To reproduce the historical SAM3 policy, use `andn_core`, the source snapshot
stored with that run, or its original Git revision. The current `ANDH-Full/Search_Confirmation.py`
redirect no longer implements the archived SAM3 pipeline or accepts its old flags.

The service accepts only loopback connections and exposes `GET /health` and
`POST /v1/candidates`. It generates candidates from the scale-5 main view;
Qwen selects one registered target candidate and the legacy PSC code performs
the existing confirmation and pixel-to-geographic conversion. If the service
is unavailable, SAM3 mode records the reason and falls back to the legacy Qwen
path. These service options belong to the historical pipeline.

## Offline grounding pairs from recorded predictions

Run `python scripts/export_grounding.py` to export the current full-test Parse
run to `out/grounding/`. Open `out/grounding/index.html` to inspect selected
frames, target descriptions, GT polygons/bboxes, and the original agent results.
`inputs.jsonl` contains only images and text for independent grounding tools;
`selected.jsonl` and `coco.json` contain the corresponding offline labels.

The exporter projects the annotation's `destination` polygon through the exact
recorded view geometry, including the renderer's map-edge clipping. It prefers
fully visible missed targets and records coverage for every GT route. Final
visual-stage text alignment is explicitly weak, not human verified; intermediate
targets without their own GT are separated into `review_candidates.jsonl`.
See the generated README for coordinate conventions and filtering details.

Check projection regressions with
`python -m unittest discover -s scripts -p test_export_grounding.py`.
