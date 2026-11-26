# 2DNav-project

## 历史空间记忆（2026-11-26）

AVDN、CityNav 和 SatNav 共用 [navcore/history.py](navcore/history.py) 的关键帧检索与航向纠偏策略，地图渲染位于 [navcore/mosaic.py](navcore/mosaic.py)。三个数据集保留各自的动作协议、候选复核和停止条件。以下步骤均以当前任务的已交付视图、公开指令和实际轨迹为输入。

1. **写入观测。** 每次访问记录视野的地面多边形、中心、航向、可见的已确认地标以及检测和复核产生的词项。按几何位姿合并连续重复渲染，保留中途离开后又返回的访问，以识别重复路线。
2. **检索关键帧。** 以当前阶段地标，或最终目标加最后一轮对话为查询。在两张照片的预算下，逐次选择边际收益最大的单帧或相邻转向帧对。收益包含新增地面覆盖、尚未覆盖的指令词、共享地标和距离。当前后视野显著重叠时优先保留前一视角，已有证据支持的地标转向帧对可优先入选。
3. **对齐几何。** 将选定观测与沿途覆盖增量较大的视图拼成北向地图，按视图有效像素掩码投影。附图保留检索照片的原始朝向，编号对应访问位置、入射转角和位移。复合图只供阅读。工具动作和目标框仍引用真实相机或工具视图。
4. **按动作纠偏。** 决策模型先给出原动作。准备放弃、最后一步仍计划移动、重复已走过的有向边、本轮连续两次移动失败后仍提出无效位移，均可触发复议。连续两个位置向同侧偏离指令航段超过 0.15 个视野高度，且拟议动作会维持或放大误差时，提供朝前且回归路线的限幅位移。在缺少航段约束且近期反复发生无效动作或复核失败时，搜索过去观测位置附近有新增覆盖的分支，同时给出回退途经点与后续查看点。若本轮接连给出越界移动，复议后仍无合法动作，可执行经过边界检查的几何建议。单次建议最多移动 0.45 个视野高度。每轮至多复议一次，与复核共享原请求总数上限。

单帧与帧对共用贪心分数 `(新增覆盖 + 2 × 新匹配词比例 + 0.5 × 含地标 + 2 × 共享地标的转向 + 0.15 × 邻近度) / 帧数`。新增面积除以当前有效视野面积，邻近度按 `1 / (1 + 距离 / 视野高度)` 计算。组成转向帧对需要时间相邻且航向差至少 25°。这些权重在配对验证与全量评测中固定。

运行入口为 `python -m AVDN.agent.cli run`、`python -m CityNav.agent.cli run` 和 `python -m SatNav.cli run`。在原先的数据集参数上添加 `--history-policy keyframe --decision-model qwen3.7-plus --model qwen3.7-flash`。用 `--history-policy off` 可运行对照。在线服务的密钥通过进程环境变量 `DASHSCOPE_API_KEY` 提供。

[配对实验脚本](experiments/keyframe_history.py) 从本地历史归档读取经过初始化的公开输入，以固定种子对 episode ID 排序。两组使用相同的 JPEG 90、4:4:4 图像编码和工具服务。只在提示词、图像、模型设置及此前全部请求一致时复用同一回答，首次分歧后在线运行。AVDN 和 CityNav 每条轨迹最多 12 轮、48 次模型请求，SatNav 为 18 轮、72 次。归档评测标签仅参与事后评分。

```powershell
python experiments/keyframe_history.py run --base current --start 40 --count 32 --out out/keyframe_history/reproduction
python experiments/keyframe_history.py report --out out/keyframe_history/reproduction
python experiments/keyframe_retrieval.py --out out/keyframe_history/retrieval.json
python -m unittest experiments.test_keyframe_history
```

### 全量配对结果

主实验共 1,032 条，决策使用 Qwen 3.7 Plus，复核使用 Qwen 3.7 Flash。配对双方使用同一条公开输入、相同工具和预算。在 5 条 CityNav 轨迹中，基线遇到过已记录的服务错误。审计将相同错误回放给双方，并逐项验证基线的最终预测、停点和请求数。最终报告中，三个数据集在历史模块首次介入之前的非历史请求分歧均为零。[逐轨迹配对记录](out/keyframe_history/full_1032/matched_results.json)

在带本地归档的工作区，用 `--base current --start 0 --count 500` 可覆盖三套数据集。实验脚本连接本机的 SAM3（8765）和 Grounding DINO（8766）。`full_1032` 目录账本合计约 204.57 元，包含技术重试。计入所有开发尝试、底座对照与大目录复测，整轮本地累计结算估算为 328.86 元，早期中断实验另有 0.71 元未结预留上界。金额按仓库费率估算，以服务商账单为准。

| 数据集与判据 | 样本数 | 历史关闭 | 历史开启 | 改对 / 改错 |
|---|---:|---:|---:|---:|
| AVDN，目标框 IoU > 0.3 | 432 | 107 | 108 | 1 / 0 |
| AVDN，目标框 IoU > 0.4 | 432 | 97 | 97 | 1 / 1 |
| CityNav，预测目标中心距真值 ≤ 20 m | 500 | 144 | 145 | 1 / 0 |
| CityNav，实际停点距真值 ≤ 20 m | 500 | 131 | 134 | 3 / 0 |
| SatNav，确认目标且实际停点距真值 ≤ 30 m | 100 | 45 | 45 | 0 / 0 |

历史模块在 AVDN、CityNav、SatNav 上分别介入 26、26、5 条。三套数据合计的逻辑模型请求数从 10,744 增至 10,805。几何修复在 AVDN 实际执行 5 次，在 CityNav 执行 7 次。一条 AVDN 轨迹连续给出越界行动后，沿已观察分支回退 0.45 个视野高度，最终 IoU 从 0 升至 0.435。另一条的 IoU 从 0.416 降至 0.304，因此严格阈值上有得有失。[前一案例的真实关键帧地图](out/keyframe_history/full_1032/AVDN/keyframe/avdn-a92b89f4f6f7688e/keyframe_maps/keyframes-004.sheet.png)

四条 CityNav 轨迹的公开目录含 136 或 190 个地标，两组均在第一次模型请求前触发价格档位的输入量检查，主表把这四条计入分母。单独将相同地标值和候选关系编码为可还原的表格后，四条均完成，两组各定位成功 1 条，实际到达均为 0 条。[大目录复测](out/keyframe_history/catalog_tables4/results.json)

归档的 AVDN `UnifiedHistoryAgent` 和 SatNav `direct_map` 底座也在相同的两款 3.7 模型下完成全量复测。叠加关键帧模块后，AVDN 的默认 IoU 成功数为 101→103，严格 IoU 为 90→91，SatNav 为 45→45。历史归档中 AVDN 的严格指标为 91/432，CityNav 的定位和实际停点为 149/500 和 97/500，SatNav 为 51/100。这些归档使用过 3.8 系列复核模型，CityNav 的决策模型也不同。[归档底座配对记录](out/keyframe_history/full_strong_avdn_sat/results.json)

全量报告包含开发样本。同一排序中，开发集和单独保留的验证集各取每个数据集 32 条。在独立验证集上，三个主指标均持平，历史模块只在 1 条 SatNav 轨迹中介入。另对 1,032 条归档轨迹做离线消融，选两帧时，最近两帧与本方法对仅在历史中出现的目标点的召回依次为 AVDN 16/24 与 21/24、CityNav 17/18 与 15/18、SatNav 5/5 与 5/5。该诊断度量视野覆盖，目标确认仍由在线配对实验检验。[开发集](out/keyframe_history/guarded_dev32/results.json) · [独立验证集](out/keyframe_history/guarded_holdout32/results.json) · [检索消融](out/keyframe_history/retrieval_final.json)

### 目标证据收集与判别的后续设计

当前导航循环已支持 SAM3、Grounding DINO、局部放大、候选定位和独立复核。AVDN 开启历史模块后的 359 条最终确认中，251 条仍未达到 IoU > 0.3。后续需区分选错实例与框不准确，将视觉工具选择写成有预算的候选判别算法。本节是第二个模块的设计，以上实验评估历史模块。

- **候选状态。** 把指令拆成类别、外观、参照物关系和顺序等可核验条件。把多工具候选投影到共同地面坐标，用掩码或框的重叠关联同一实例。对每个实例和条件保存支持、矛盾或未知，记录视图、裁剪区域和证据出处。同一原图上的重复裁剪只更新相应条件一次。
- **主动取证。** 设候选归一化权重为 `p_i`。每种可用操作能核验若干条件，据此把候选对分成能区分、尚不可区分两类。在工具预算内，优先选择能区分最多高权重候选对的操作，按 `Σ p_i p_j / 操作成本` 对可区分的候选对求和。例如两栋楼的屋顶近似，而指令给出“车位以南”，就裁出能同时容纳两栋楼与车位的区域，直接比较地面方位。如果两栋楼都位于南侧，再用 Zoom 核验屋顶颜色或形状。SAM 可以给出边界，几何关系由边界与参照物位置计算。
- **判别与验收。** 新观测只更新可见条件。领先候选得到关键关系支持、没有尚未解释的硬矛盾，且超过次选的分差阈值后，才提交原始相机视图中的框给独立复核。阈值在开发集锁定。用相同请求和工具上限比较检测后直接复核、固定多尺度裁剪和主动取证，另外报告真目标进入候选集的比例、混淆实例改对/改错数、每次成功的平均工具调用数。再做历史开关与主动取证开关的四组交叉消融，衡量各自贡献。

## 2026-10-23 在线 Agent 历史记录

当时的工作目录对应 [第 06 阶段：harness 重构版](out/06_harness_refactor/README.md)，已从 Jev 复核实验回退至加入 Jev 之前。该快照的 AVDN/CityNav 的 32 个 Python 文件与 `tests/refactor_online_compare/runtime_after` 一致。第 07 阶段已归档，第 08 阶段记录了 Jev 搜索证据工具设计。

[01–08 实验输出总索引](out/README.md) · [当前代码身份与哈希](out/current_code_version.json) · [下一版设计](out/08_jev_evidence_design/jev_evidence_design_20261023/plan.md)

本次代码快照包含当前在线包、`tests/nav_offline` 离线工具及配套回归测试。`out/`、数据集、权重和服务环境仅保存在本地；上面的实验报告链接需要本地归档。入口测试中的两项历史一致性检查还依赖 `out/agent_refactor_20261021/before_refactor.zip`。

旧 Jev 复核代码保存在本地分支 `codex/jev-review-archive-20261023`（提交 `b100fa589b77a1298a7077b94f26f3e343552154`），完整源码压缩包为 `out/07_jev_review/jev_review_archive_20261023/jev_review_code.zip`。恢复旧版时使用独立工作目录，避免覆盖当前版本。

AVDN 和 CityNav 各自使用 `run.py → analysis.py → loop.py`；全部系统提示位于各自 `prompts.py`，执行能力位于 `tools/`。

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
