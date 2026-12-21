# ArkCCIP　干员数据集工作流

从干员立绘生成 1024 × 1024 训练图片。ComfyUI 负责参考图编辑，CCIP 筛选身份，网页支持逐张复核和撤回。

**[下载 Windows x64 便携包](https://github.com/xijieminxin/ArkCCIP/releases/latest)** · [开发交接](HANDOFF.md)

请下载 Release 中的 ArkCCIP-Windows-x64 压缩包。包内含 ArkCCIP 的 Python 运行环境、CCIP 和检测器。**ComfyUI、其 Python 环境和生图权重需另行准备**。GitHub 自动生成的 Source code 仅含源码及配置示例。

从 v2026.12.17 升级时，先结束任务并退出旧服务。建议解压到新目录，备份并按需迁移 input、incoming、dataset、state 和 prompts.json。旧版 sd-server 与仅含 folder 的配置不能直接启动新版生图。请按下节配置 ComfyUI。

## 拒绝后重新生成

生图中可以撤销人工决定，点击“插队重新生成”会在当前图完成后按点击顺序优先处理，再继续原队列。等待期间撤销拒绝会跳过该图，已开始的生成不会中断。空闲时在“拒绝”中点击“重新生成此图”，或使用 Start 旁的批量按钮。每个未补图的拒绝项生成一张新图，使用当前生图设置，重新抽取提示词并审核。请保持原批次的 CCIP 型号。旧图保留，已补图的拒绝项不重复加入队列。若新图仍不合适，可拒绝新图继续补图。请在开始下一批前完成操作。

## 换电脑或更换盘符

完整解压 Windows 便携包，确认打开网页.bat 旁边有 runtime/python.exe 和 launch_web.py。源码压缩包没有运行环境。配置文件 model/local.json 的相对路径以 ArkCCIP 根目录为基准。建议把 ComfyUI 与 ArkCCIP 放在同一父目录，使用下文的相对路径示例。默认模型目录为 ComfyUI/models。

支持自动查找 ArkCCIP 内或同级的 ComfyUI 和 ComfyUI_windows_portable/ComfyUI。Windows 便携版使用 ComfyUI 旁的 python_embeded/python.exe。其他布局可设置 comfy_python 指向已安装 ComfyUI 依赖的解释器。迁移时检查 comfy_core、comfy_models 和 comfy_python，删除失效的覆盖项。复制旧 .venv 后若 pyvenv.cfg 指向原电脑，请在目标电脑重建该环境。

## 从文件夹到数据集

1. 将 Windows x64 便携包完整解压到可写目录。双击 **打开网页.bat**。将窗口显示的本机地址复制到浏览器，关闭提示窗口后服务继续运行，启动时不会自动加载生图模型。
2. 将每位干员的立绘文件夹放进 **input**。文件夹名是干员标签。一个干员也能处理，不要求完整图鉴。
3. 按下节配置 ComfyUI，刷新目录，确认模型就绪后点击 **Start**。
4. 在 **dataset/images** 中查看通过项，在 **dataset/labels.jsonl** 读取训练标签。只有符合审核规则或经人工确认的图片才会写入。图片可能全部进入复核，本批已通过的图片在生成期间也可点击“拒绝并移出数据集”。程序会撤下该图的训练标注，归档未修改的交付副本，保留 incoming 原图。任务结束后可以在“拒绝”中重新确认。

```text
ArkCCIP/
  打开网页.bat
  input/
    阿米娅/
      精一.png
      精二.png
      近卫升变/
        触及星辰.png
    能天使/
      精一.png
  model/local.json
  dataset/
    images/
    labels.jsonl
```

也支持整套按首字母分组的目录，例如 `input/A/阿米娅/精一.png`、`input/#/12F/精一.png`、`input/D/德克萨斯/缄默德克萨斯/精二.png`。可混放字母分组和平铺干员目录，同名干员合并。字母目录内直接有图片时，该目录会被当作单字母干员（如 W），不要在分组根部放封面。字母或 # 分组不作为标签。各干员下的皮肤、升变、异格和形态都使用所属干员名。

### 8GB 显存 + 32GB 内存（实验）

此选项在 main 分支源码中提供。旧便携包如果没有“硬件配置”，先退出服务，备份项目，再将本版本根目录下的 Python 文件和 index.html 一起更新到便携包。保留原有配置、环境与数据。

在网页选择生图工作流，再选“硬件配置 → NVIDIA 8GB 显存 + 32GB 内存”。先试 Qwen 单阶段，每位生成 1 张。需要精修时选“Qwen 编辑 + Krea 2 精修”，准备两组文件。单独使用 Krea 原图重绘仅需 Krea 组。网页会列出当前需要的文件，点击链接下载到 ComfyUI 的 models 目录下对应子目录，保留原文件名，完成后刷新目录。切回“自动选择设备”可恢复手动选模。

| 阶段 | 子目录 | 下载权重 |
|---|---|---|
| qwen | diffusion_models | [NoctQA_V1_int8_convrot.safetensors](https://huggingface.co/Noctaluna/Noct-Q-Anime-Uncensored-Qwen-Image-2.1/resolve/main/NoctQA_V1_int8_convrot.safetensors) |
| qwen | text_encoders | [qwen3vl_8b_w4a8.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_w4a8.safetensors) |
| qwen | vae | [qwen_image_2.1_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors) |
| krea | diffusion_models | [krea2_turbo_anime_int4_w4a4.safetensors](https://civitai.com/api/download/models/3435333?format=SafeTensor&fp=int4&type=Model) |
| krea | text_encoders | [qwen3vl_4b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors) |
| krea | vae | [qwen_image_vae.safetensors](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors) |
| krea | loras | [krea2_style_reference.safetensors](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/loras/krea2_style_reference.safetensors) |

[Krea2-Anime v3.0 文件列表](https://civarchive.com/models/2908999?modelVersionId=3435333) 中选择 INT4 W4A4。下载需要登录 CivitAI，若返回 401 请先在浏览器登录。该文件的 SHA256 为 `2c8b34b8833a5a36d522b4fc8a7b67c25164246903dc3cd19f584cf186def66e`。

预设固定单张参考图，使用 CPU 运行 VAE，关闭动态显存、锁页内存和节点缓存，启用低显存卸载并预留 1 GB 显存。分辨率保持 1024 × 1024。需要支持 W4A8、ConvRot W4A4 和上述启动参数的 ComfyUI 环境。量化可能损失细节，卸载会增加延迟和系统内存开销。尚未在 8GB 显卡和 32GB 内存的设备上实测，文件大小不代表峰值显存。若双阶段内存不足，请切回 Qwen 单阶段。

### Krea 2 Turbo 重绘

需要改变动作和背景时，在“生图工作流”选择“Qwen 编辑 + Krea 2 精修”。Qwen 使用 model/local.json 的 preferred_files，25 步、CFG 3，应用固定负面提示词。ComfyUI 将编辑结果解码，再用 Krea 的 VAE 编码，以 0.10 强度精修。网页模型选择和步数仅用于 Krea 阶段。两阶段会增加耗时。

仅有 Krea 权重时选择“Krea 2 · 原图重绘”，以第一张参考图为底图，重绘强度 0.42，动作和背景变化有限。两种 Krea 模式在审核前自动提亮偏暗成图，正常亮度的图片和参考立绘保持原样。两种模式均使用 1–3 张参考图和风格 LoRA，Krea 默认 8 步、CFG 1、Euler、simple，负面条件置零。角色身份仍需 CCIP 和人工复核。切换流程时请使用新批次编号，避免与旧图冲突。

相对于 ComfyUI 的模型目录，默认文件如下。主模型使用本地 Anime FP8 版本，配套组件可从 [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2/tree/main) 获取。

- `diffusion_models/krea2_turbo_anime_fp8_e4m3.safetensors`
- `text_encoders/qwen3vl_4b_fp8_scaled.safetensors`
- `vae/qwen_image_vae.safetensors`
- `loras/krea2_style_reference.safetensors`

### Qwen 参考编辑

ArkCCIP 使用 ComfyUI 的 TextEncodeQwenImage21 节点，按需启动独立进程。已在 Windows、ComfyUI 0.47.3 和 NVIDIA GPU 上验证。请先准备能独立运行的 ComfyUI 环境，确保安装目录下有 main.py 和 .venv/Scripts/python.exe。已有的运行实例无需手动连接。

将 `model/local.example.json` 复制为 `model/local.json`，按实际安装位置填写以下两个路径。默认布局为 ArkCCIP/ComfyUI 和其下的 models，使用默认布局时可以省略配置。ArkCCIP/models 单独存放 CCIP 和检测器。

如果 Windows 拒绝枚举 ComfyUI 根目录，且已有与当前环境匹配的独立核心代码副本，可将可选字段 `comfy_core` 设为该副本中 main.py 所在的绝对路径。升级时同步更新副本。迁移时请检查这个路径是否仍有效。

~~~json
{
  "comfyui": "../ComfyUI"
}
~~~

网页“选择生图模型”按下列目录及子目录列出 .safetensors 文件，不限制型号或文件名。只有一个候选时自动选中。多个候选时可在网页选择，或在 model/local.json 的 preferred_files 对象设置 dit、text、vae，值为各自目录下的相对路径（使用 / 分隔）。下表仅为示例。请自行选择兼容 TextEncodeQwenImage21 的权重，当前加载器不支持 GGUF。

| 相对 ComfyUI 模型目录 | 用途 |
|---|---|
| diffusion_models/NoctQA_V1_int8_convrot.safetensors | 二次元微调主模型 |
| text_encoders/qwen3vl_8b_int8_convrot.safetensors | 编码器 |
| vae/qwen_image_2.1_vae_bf16.safetensors | VAE |

按本机 NoctQ_Anime_V1_workflow.json 采用 Euler、simple、CFG 3、默认 25 步。参考编辑使用 1–3 个 LoadImage，采样潜变量来自 TextEncodeQwenImage21 的第三个输出。固定 1024 方图，不额外加载 LoRA。设备可选自动、低显存 NVIDIA、CPU。若显存紧张，先关闭其他占用显存的任务。启动问题查看 state/engine.log。

## 页面操作

- 每位默认生成 1 张，默认选取 1 张参考，按需要可改到 3 张。优先选择主目录中的精一、精零、默认、精二立绘。正向提示词固定以 `keep the same character` 开头。修改 prompts.json 可自定义动作和背景。默认提供 64 个英文动作和 64 个以罗德岛、龙门及泰拉各地为灵感的英文背景，共 4096 种组合。每位每批最多抽取 1000 个不同组合。更新词库后，旧批次编号对应的提示词会变化。指定张数是生成数量，最终入库数取决于审核结果。
- 默认批次编号 42。保持输入、权重、生成设置和批次编号不变，再按 Start 会复用已完成的图片并重新审核。想生成另一批请更换批次编号。默认使用 25 步。
- 暂停会在安全的处理边界生效，已发送的单张推理可能先完成。继续会恢复处理。停止会结束当前工作流，保留处理完成的图片和缓存。关闭网页不等于停止任务，重新双击可回到监控页。结束使用时点击「退出服务」。
- 原始 input 只读。标准化副本写入 references_1024，图片统一为 **1024 × 1024 PNG**，等比缩放，居中补透明边或白边。Qwen 输入、请求尺寸、生成结果及交付图片均为 1024 方图。检测器和 CCIP 内部会分别转换成模型要求的张量大小。
- 所有生成图保存在 incoming。审核记录保存在 state/latest.csv 和 state/latest.json，页面可下载。中断时已入库的图片仍保留。dataset 是累计训练集。拒绝或撤销已通过项时，对应的程序生成副本移到 state/withdrawn。手动修改过的副本不会被覆盖。

## 一致性与标注

同一份 input 用于建库和校准。程序对有效立绘轮流留出，排除当前图和同一皮肤的多形态图片，比较头部、半身、全身和两种组合。移除该身份的所有参考还会得到模拟库外样本。只有一组有效立绘的干员保留在图库中，不计算其跨造型命中率。坏图、空目录与无效参考会跳过。只有检测异常参考可用的干员保留一张用于生图，结果交人工判断。

自动审核采用目标排名、CCIP 差异上限、前两名差值及人物检测结果。符合校准条件时使用拟合规则。样本不足时使用 CCIP 参考阈值和均衡权重，只有一位干员时无法比较其他身份，仅按距离与检测情况初筛。距离不是概率，校准命中率不能代表生成图片精确率。应先抽查换装、侧脸和容易混淆的干员。文件去重以 SHA-256 为依据。

每行标注包含 file、character_id、width、height、sha256、source_sha256、verified_by 和 generated_with 等字段。requested_tags_unverified 是期望的动作和背景提示词，未对这些属性做独立识别。身份训练可直接读取 file 和 character_id。

## 组件说明

- workflow.py 负责调度和监控，generate.py 规划提示词，local_qwen.py 对接本机推理，vision.py 和 pipeline.py 处理图像、校准、审核及入库，app.py 与 index.html 提供本地网页。
- [CCIP 权重与评测](https://huggingface.co/deepghs/ccip_onnx)、[头部检测](https://huggingface.co/deepghs/anime_head_detection)、[人物检测](https://huggingface.co/deepghs/anime_person_detection) 和 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 保留各自许可。运行库许可与声明见 runtime/LICENSE.txt 和 runtime/vendor 中的包及 dist-info。
