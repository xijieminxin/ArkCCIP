# ArkCCIP　干员数据集工作流

从干员立绘生成 1024 × 1024 训练图片。ComfyUI 负责参考图编辑，CCIP 筛选身份，网页支持逐张复核和撤回。

**[下载 Windows x64 便携包](https://github.com/xijieminxin/ArkCCIP/releases/latest)** · [开发交接](HANDOFF.md)

请下载 Release 中的 ArkCCIP-Windows-x64 压缩包。包内含 ArkCCIP 的 Python 运行环境、CCIP 和检测器。**ComfyUI、其 Python 环境和生图权重需另行准备**。GitHub 自动生成的 Source code 仅含源码及配置示例。

从 v2026.12.17 升级时，先结束任务并退出旧服务。建议解压到新目录，备份并按需迁移 input、incoming、dataset、state 和 prompts.json。旧版 sd-server 与仅含 folder 的配置不能直接启动新版生图。请按下节配置 ComfyUI。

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

也支持整套按首字母分组的目录，例如 `input/A/阿米娅/精一.png`、`input/#/12F/精一.png`、`input/D/德克萨斯/缄默德克萨斯/精二.png`。一批使用一种目录结构。字母或 # 分组不作为标签。各干员下的皮肤、升变、异格和形态都使用所属干员名。

### ComfyUI 与 Noct Q Anime V1

ArkCCIP 使用 ComfyUI 的 TextEncodeQwenImage21 节点，按需启动独立进程。已在 Windows、ComfyUI 0.47.3 和 NVIDIA GPU 上验证。请先准备能独立运行的 ComfyUI 环境，确保安装目录下有 main.py 和 .venv/Scripts/python.exe。已有的运行实例无需手动连接。

将 `model/local.example.json` 复制为 `model/local.json`，按实际安装位置填写以下两个路径。默认布局为 ArkCCIP/ComfyUI 和其下的 models，使用默认布局时可以省略配置。ArkCCIP/models 单独存放 CCIP 和检测器。

如果 Windows 拒绝枚举 ComfyUI 根目录，且已有与当前环境匹配的独立核心代码副本，可将可选字段 `comfy_core` 设为该副本中 main.py 所在的绝对路径。升级时同步更新副本。迁移时请检查这个路径是否仍有效。

~~~json
{
  "comfyui": "D:/AI/ComfyUI",
  "comfy_models": "D:/AI/ComfyUI/models"
}
~~~

| 相对 ComfyUI 模型目录 | 用途 |
|---|---|
| diffusion_models/NoctQA_V1_int8_convrot.safetensors | 二次元微调主模型 |
| text_encoders/qwen3vl_8b_int8_convrot.safetensors | 编码器 |
| vae/qwen_image_2.1_vae_bf16.safetensors | VAE |

按本机 NoctQ_Anime_V1_workflow.json 采用 Euler、simple、CFG 3、默认 25 步。参考编辑使用 1–3 个 LoadImage，采样潜变量来自 TextEncodeQwenImage21 的第三个输出。固定 1024 方图，不额外加载 LoRA。缺少指定权重时提示错误。设备可选自动、低显存 NVIDIA、CPU。若显存紧张，先关闭其他占用显存的任务。启动问题查看 state/engine.log。

## 页面操作

- 每位默认生成 1 张，默认选取 1 张参考，按需要可改到 3 张。优先选择主目录中的精一、精零、默认、精二立绘。正向提示词固定以 `keep the same character` 开头。修改 prompts.json 可自定义动作和背景。默认 6 种动作和 5 种背景，每位每批最多 30 种组合。指定张数是生成数量，最终入库数取决于审核结果。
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
