# ArkCCIP 开发交接｜给下一位 AI 和维护者

更新于 2026-12-18。请在包含 app.py 的 ArkCCIP 项目根目录操作。所有相对路径均以项目根目录为基准。日常操作另见 [README.md](README.md)。

## 1. 接手时先做什么

1. 先阅读本节和第 3 节。检查用户本轮要求，再决定是否需要动代码。若只是查看现状，读文件和网页状态即可。不要为验证界面主动点击 Start，它会调用本地模型并写入累计数据集。
2. 查看 `state/web.json`，用其中的端口访问本机 `/status`，比对 instance。若 job 非空，先保留运行现场，避免替换脚本、移动输入或重启。网页服务可能一直在后台，旧进程不会自动重载 Python 修改。
3. 确认 `model/local.json`、`input/` 和 `dataset/labels.jsonl` 的实际位置。项目包含用户数据及大文件。只改任务相关文件，避免递归扫描权重内容、清空 state 或覆盖原始立绘。修改入库逻辑前先备份清单和对应图片。
4. 做小范围修改，按第 7 节验证。交付时说明改了什么、实测范围、未验证项目、用户是否需要重启。本文记录当前实现，若代码有变化，请同步更新。

**用户已明确的产品要求**

- Windows 用户双击 **打开网页.bat**，只通过本地网页操作和监控。保留 Python 工作流、便携运行环境和中文界面。不要改回独立 EXE 入口，也不要要求用户在终端配置环境。
- 只需要将按干员命名的文件夹放入 input，配置好 ComfyUI，点 Start 即完成生成、身份审核、标注和入库。允许单干员、不完整图鉴和嵌套皮肤目录。
- 同一批立绘既是生图参考，也是 CCIP 建库和校准来源。早期提及的 D 盘“新建文件夹 (3)”只代表目录样例，不能写死为输入路径或完整名单。
- 交付图片统一为 1024 × 1024。保留原图，等比缩放并补边。检测器与特征模型可以使用各自要求的内部张量尺寸。

## 2. 本机使用与迁移

### 启动和操作

1. 双击 [打开网页.bat](打开网页.bat)，将显示的本机地址复制到浏览器。关闭提示窗口后服务继续运行。重复双击可查看当前地址。端口在服务重新启动后可能变化。
2. 放入例如 `input/阿米娅/精一.png`、`input/阿米娅/皮肤/造型.png`。也可以整批用 `input/A/阿米娅/精一.png` 或 `input/#/12F/精一.png`。同批使用一种结构。嵌套形态沿用所属干员标签，若需区分身份，应在建库前拆成独立干员目录。支持 PNG、JPG、JPEG、WEBP、BMP。
3. 点 **刷新目录**，确认工作目录、干员数、生成组件、CCIP 状态。CCIP 可选 lite（24 轻量）或 b36（B36 标准）。缺权重时展开“下载或校验 CCIP”，点“准备 CCIP”，该步骤可能联网。
4. 首次建议每位 1 张、参考 1 张、自动选择设备、批次 42。参考数 1–3，默认采样 25 步。点 **Start**。生成张数不保证等于入库张数。暂停可能等待当前推理完成。停止后已完成的输出保留。
5. 生图期间可在“通过”中逐张点“拒绝并移出数据集”。Console.active_project 与 Project.live_report 在 review_lock 保护下同步改判和后续入库。其余改判请等任务结束，按状态筛选，放大对照头部、耳角、瞳色、发型和近似干员。点“确认是 …”或“拒绝”。“撤销人工决定”会恢复算法结论，若算法原先通过，图片仍会留在训练集。先完成本批复核，再开新批次。
6. 关闭网页标签页后服务仍在运行。要关服务，先停止任务并等待结束，再点“退出服务”。改过 Python 代码后用此方式退出，重新双击 BAT。

### ComfyUI 模型选择

ArkCCIP 使用 ComfyUI 的 TextEncodeQwenImage21 节点，按需启动独立进程。已在 Windows、ComfyUI 0.47.3 和 NVIDIA GPU 上验证。请先准备能独立运行的 ComfyUI 环境，确保安装目录下有 main.py 和 .venv/Scripts/python.exe。已有的运行实例无需手动连接。

将 `model/local.example.json` 复制为 `model/local.json`，按实际安装位置填写以下两个路径。默认布局为 ArkCCIP/ComfyUI 和其下的 models，使用默认布局时可以省略配置。ArkCCIP/models 单独存放 CCIP 和检测器。

如果 Windows 拒绝枚举 ComfyUI 根目录，且已有与当前环境匹配的独立核心代码副本，可将可选字段 `comfy_core` 设为该副本中 main.py 所在的绝对路径。升级时同步更新副本。迁移时请检查这个路径是否仍有效。

~~~json
{
  "comfyui": "D:/AI/ComfyUI",
  "comfy_models": "D:/AI/ComfyUI/models"
}
~~~

网页“选择生图模型”按下列目录及子目录列出 .safetensors 文件，不限制型号或文件名。只有一个候选时自动选中。多个候选时可在网页选择，或在 model/local.json 的 preferred_files 对象设置 dit、text、vae，值为各自目录下的相对路径（使用 / 分隔）。下表仅为示例。请自行选择兼容 TextEncodeQwenImage21 的权重，当前加载器不支持 GGUF。

| 相对 ComfyUI 模型目录 | 用途 |
|---|---|
| diffusion_models/NoctQA_V1_int8_convrot.safetensors | 二次元微调主模型 |
| text_encoders/qwen3vl_8b_int8_convrot.safetensors | 编码器 |
| vae/qwen_image_2.1_vae_bf16.safetensors | VAE |

按本机 NoctQ_Anime_V1_workflow.json 采用 Euler、simple、CFG 3、默认 25 步。参考编辑使用 1–3 个 LoadImage，采样潜变量来自 TextEncodeQwenImage21 的第三个输出。固定 1024 方图，不额外加载 LoRA。设备可选自动、低显存 NVIDIA、CPU。若显存紧张，先关闭其他占用显存的任务。启动问题查看 state/engine.log。

### 硬件配置与量化

网页 device=8g 使用 local_qwen.py 的 SMALL_QWEN、SMALL_KREA 和 SMALL_FLAGS。small_assets 提供下载清单，后端独立绑定预设，workflow.py 限定一张参考图。安装与测试边界见 README。Krea 双阶段以 Qwen 解码图作为输入，用独立 VAE 再编码，重绘强度 0.10，原图重绘模式使用 0.42。两种 Krea 输出在 CCIP 前调用 vision.lift_dark_scene。

quantize_krea.py 是独立的开发工具，依赖 ComfyUI 解释器、CUDA 和 comfy_kitchen。它从本地 Anime FP8 权重生成混合 NVFP4 副本，仅在配置了 comfy_models 时使用。8GB 预设直接使用作者发布的 INT4，不调用该工具。

## 3. 按调用顺序读代码

| 文件与关键入口 | 责任与修改边界 |
|---|---|
| [打开网页.bat](打开网页.bat) → [launch_web.py](launch_web.py) | 通过内置 Python 启动或复用本地服务，核验实例和首页后显示本地端口及网址，由用户自行连接。 |
| [index.html](index.html) ↔ [app.py](app.py) | 单页 HTML、CSS、JS 直接由 Handler 提供。serve() 绑定 127.0.0.1 的动态端口。Console.post() 分派任务、控制与人工决定，Console.info() 汇总状态。改页面字段时同时检查请求参数和后端默认值。 |
| [workflow.py](workflow.py) | Monitor.execute() 是主流程。依次建库、视情况校准、生成任务，然后通过 stream() 逐张 render → audit → publish → save。Monitor.check() 处理暂停和停止。长循环需要保留检查点。 |
| [vision.py](vision.py) | weights() 校验资源，standard_png() 统一图片，regions() 取得头部、半身、全身，Engine.extract() 生成特征，differences() 比较距离。改预处理或特征格式时检查 pipeline.REV、缓存键和旧校准失效逻辑。 |
| [pipeline.py](pipeline.py) | Project.build() 建库，calibrate() 校准，rank() 聚合身份，outcome() 给出结论，audit() 处理去重和复核，decide() 保存人工决定，publish() 同步训练集。涉及标签准确性的核心文件。 |
| [generate.py](generate.py) 与 [prompts.json](prompts.json) | plan() 选参考、组合提示词并写任务。按目录深度优先，同层按精一、精零、默认、精二排序。固定前缀为 `keep the same character`。pose 使用英文动名词短语，background 使用带冠词的英文场景名词短语，均不带句末标点。组合无放回抽样，每位上限为组合总数与 1000 的较小值。网页默认值由 workflow 传入，不能只看 plan() 的函数默认值。 |
| [local_qwen.py](local_qwen.py) | locate() 找权重，LocalQwen.start() 拉起独立 ComfyUI，graph() 构建节点，infer() 提交 /prompt 并轮询 /history/{prompt_id}，render() 检查已有输出和生成记录。上下文结束时关闭推理进程。启动监控网页不会加载生成模型。 |

### 网页通信约定

- GET /status 返回 job、stage、logs、进度、error、instance 等。GET /info?model=lite 返回工作目录和模型等信息。/rows 用于筛选分页，/thumb 用于图片，/csv、/labels、/tasks、/calibration、/engine-log 用于导出或诊断。具体参数以 Handler.do_GET() 为准。
- POST /run 只接受有效本机 Host、X-Ark-Key 会话令牌、Content-Type 为 application/json 且请求体为 1–4096 字节。保持本机绑定与检查，不把令牌写入交接或日志。
- 主任务字段为 job=workflow、model、count、refCount、seed、steps、device。其他 job 包括 models、pause、resume、stop、decide、exit。decide 使用 batch、index、value 和 model，value 取 accepted、rejected 或 JSON null。批次变化后必须刷新，避免旧页面改到新行。

## 4. 一致性判定与局限

1. 至少两位干员时执行校准。轮流留出参考并排除同组形态，比较不同区域权重，模拟库外样本。只有一个有效造型组时不能证明跨造型识别效果。校准可用要求包括至少 10 个已知样本、至少两个身份、存在未知或模拟对照并有样本通过。见 evaluate()。
2. rank() 对三个区域距离做加权，每个身份只取距离最小的参考，再对不同干员排序。距离越小越相似。margin = 第二名距离 − 第一名距离。例如 0.32 − 0.29 = 0.03，差距小意味着候选接近。距离不能解释为百分比置信度。
3. 当前建库和验证签名匹配且校准就绪时使用拟合规则。网页流式审核否则采用均衡权重、对应模型 BASE 阈值、最小差距 0.05，并检查头部距离。单干员跳过跨身份比较，仍可能自动通过。少样本结果建议逐张复核。
4. accepted 表示自动或人工通过。review 表示检测异常、距离较大或候选过近等需要人工判断。rejected 可由明显错认或人工拒绝产生。blocked 包括重复、不可读或目标缺失等情况，禁止人工强行放行。排查以每行 reasons 为准。
5. 拟合结果无法保证换装后身份正确。建议保留独立人工标注的换装和易混淆样本，分别统计误放与漏放。训练和评估应避免同一参考衍生的近似图跨集合泄漏。

## 5. 从一张图追溯完整记录

以干员“阿米娅”为例，先在 labels.jsonl 找 character_id，再用 source 定位 incoming 文件。文件名去掉扩展名即任务 ID，可回查 state/generated 下同名 JSON。即使最新任务表被替换，也应先检查这份逐图记录。

| 路径 | 内容和保留策略 |
|---|---|
| input/、references_1024/ | 原始立绘和标准化副本。勿覆盖原图。 |
| state/*-gallery.npz、*-calibration.json、*-calibration.csv、*-skipped_refs.json | 按识别模型区分的图库、校准结果、跳过参考。校准源还可能包含 validation/。 |
| state/tasks.jsonl、state/generated/ | 当前任务计划和逐图生成记录。后者与 incoming 配对用于复用。 |
| incoming/干员/任务ID.png | 生成候选，包含未通过项。不能直接整目录当训练集。 |
| state/latest.json、state/latest.csv | 最近一批审核明细。需要历史审计时在下一批前备份，连同 tasks.jsonl 和校准文件一起保存。 |
| dataset/images/干员/源哈希.png、dataset/labels.jsonl | 累计交付图片和逐行 JSON 清单。训练以清单为准。 |
| state/withdrawn/ | 撤回时归档的未被外部修改过的交付图。 |

**标注契约**　file 相对 dataset/，character_id 为身份标签，width 和 height 均为 1024。source 相对 incoming/。source_sha256 针对候选文件，sha256 针对标准化交付副本。verified_by 为 ccip 或 manual。generated_with 记录生成信息。requested_tags_unverified 只说明请求过的动作、衣服等，未经属性识别，不能直接作为真实属性监督标签。

**复用与撤回**　任务 ID 取干员、参考哈希、提示词、批次种子、重试来源、尺寸和引擎签名的 SHA-256 前 20 个十六进制字符。输入相同可复用并重新审核。想要新图先改批次。已有文件与生成记录不符时会拒绝覆盖。publish() 依据 source_sha256 维护累计清单，人工改判前校验批次和候选内容。开发时保持 safe_path、摘要校验与写入保护。多文件更新并非单一数据库事务，中断后应核对清单与图片。

## 6. 排障顺序

| 现象 | 优先检查 |
|---|---|
| 双击后未显示地址 | 检查 BAT 错误窗口和 state/startup.log。启动器不会自动打开浏览器。 |
| 提示缺少 numpy 等 | 检查 runtime/python.exe、runtime/python314._pth 和 runtime/vendor 是否完整。优先恢复便携包，避免误用系统 Python。 |
| 页面显示无干员 | 核对网页工作目录、input 层级、扩展名、跳过报告。只把图片放在 input 根层无法确定干员名。 |
| 检测到权重但生成失败 | 查看网页运行记录与 state/engine.log，核对三组件路径、版本、引擎 DLL 和可用显存。低显存模式仍失败时检查系统内存。 |
| 全部待复核或入库数为零 | 查 latest.json 的 reasons、target、top、margin 和对应校准 ready。先抽查参考质量和身份混淆，不要直接放宽阈值。 |
| 重开后仍显示旧界面或旧代码 | 确认工作目录和实例。任务结束后退出服务，重新启动并刷新浏览器。 |

## 7. 开发验证与当前状态

以下命令仅供维护者在项目根目录使用 PowerShell。普通用户只需要 BAT 和网页。

~~~powershell
& '.\打开网页.bat' --check
& '.\runtime\python.exe' -B -X utf8 -m unittest -v test_ark
~~~

- --check 仅验证模块导入。另需验证冷启动、重复启动复用、首页和 /status 可读、空闲退出。使用临时项目副本测试启动器，避免向正在运行的用户服务发送退出请求。
- [test_ark.py](test_ark.py) 使用临时目录和替身网络，覆盖校准、单身份、目录分组、重复拦截、人工改判、导出保护、重试规划和模拟工作流等。2026-12-18 复跑 16 项全部通过。此前已验证 BAT 启动和服务复用。本轮文档交接未重跑真实推理、跨设备部署或大规模准确率评测。
- 新增测试优先用 Project(临时目录)。若设置 ARK_HOME，应在导入 pipeline 之前设置，并限定在测试子进程。launch_web.py 仍会在脚本所在目录写快捷方式，隔离测试时使用副本。
- 如用户要求实机端到端验收，使用独立测试目录和小批量样本。验证候选与记录配对、通过项尺寸与摘要、拒绝后清单移除、重复运行不重复入库。记录模型版本、批次、设备和失败原因。

### 已知维护风险与后续选项

- 引擎签名使用步数、组件路径、修改时间、大小和负面提示词等信息。同名同大小替换权重可能误用旧结果。临时规避可换批次，长期可引入缓存过的权重摘要并测试旧记录兼容性。
- plan(retry=True) 已能生成 retry.jsonl。当前 Monitor.execute() 主流程只消费 tasks.jsonl。要实现网页“一键重试拒绝项”，还需补充任务分派、结果合并、历史追踪和测试。
- latest 只保留当前批次。若要长期回查，先设计批次快照与人工改判历史。大批量运行前还应评估逐图重写清单和报告的开销。
- 上述为维护建议。下一位 AI 应按用户新的明确任务选择范围，无需主动改动生产数据或启动模型。
