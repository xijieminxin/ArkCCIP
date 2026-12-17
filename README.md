
# ArkCCIP　干员数据集工作流

## 从文件夹到数据集

1. 将 Windows x64 便携包完整解压到可写目录。双击 **打开网页.bat**。程序在本机浏览器显示监控页，保持待机，启动时不会自动加载生图模型。
2. 将每位干员的立绘文件夹放进 **input**。文件夹名是干员标签。一个干员也能处理，不要求完整图鉴。
3. 将本地 **Qwen-Image 2.1** 权重组件放进 **model**。页面会显示检测结果，文件就绪后点 **Start**。请保留程序自带的 **models** 目录，里面是识别模型。
4. 在 **dataset/images** 中查看通过项，在 **dataset/labels.jsonl** 读取训练标签。只有符合审核规则或经人工确认的图片才会写入。图片可能全部进入复核，审核结束后可以在网页改判。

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
  model/
    qwen-image-2.1-Q8_0.gguf
    Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf
    mmproj-F16.gguf
    qwen_image_2.1_vae_bf16.safetensors
  dataset/
    images/
    labels.jsonl
```

也支持整套按首字母分组的目录，例如 `input/A/阿米娅/精一.png`、`input/#/12F/精一.png`、`input/D/德克萨斯/缄默德克萨斯/精二.png`。一批使用一种目录结构。字母或 # 分组不作为标签。各干员下的皮肤、升变、异格和形态都使用所属干员名。

## 模型与设备

- Windows 包带有 Python、ONNX Runtime、CCIP 两个版本以及 stable-diffusion.cpp Windows CUDA 推理引擎。**不包含 Qwen 权重**。model 内可直接放文件，或沿用 diffusion_models、text_encoders、vae 子目录。建议只放一套生成模型，避免混用版本。按示例保留可辨识的标准文件名。
- 适配 [stable-diffusion.cpp 的 Qwen-Image 2.1 图像编辑格式](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/qwen_image_2.1.md)。支持 GGUF 主模型配 Qwen3-VL-8B GGUF、mmproj 和专用 VAE，也能识别兼容的独立 safetensors 主模型和带视觉部分的 Qwen3-VL-8B 编码器。单个主模型文件不足以完成图像编辑。不支持将未转换的 Diffusers 分片直接放入。仅在存在 model/local.json 时按其中的 folder 字段补找已有权重，model 内的组件优先。
- 本地生成引擎只在任务需要生成新图时加载，并在任务结束后关闭。没有云端生图、API Key 或付费调用。CCIP 权重缺失时，可在网页的模型检测区手动准备。模型下载需要网络，并执行 SHA-256 校验。
- 默认使用自动设备选择，可在页面选择低显存 NVIDIA 模式或 CPU。CPU 也需要足够的空闲内存。显存或系统内存不足时请暂缓启动，换设备或释放资源后再继续。若发生故障，展开运行记录查看本地引擎日志。Windows 系统提示缺少 DLL 时可安装 [Microsoft Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。
- 本机工作区已经配置现有模型路径。分发压缩包不携带这台电脑的路径。迁移时复制完整程序和本地权重组件。源代码包是开发版，可双击由桌面 Python 关联的「网页监控.pyw」。需 Python 3.11 或更新版本、可用的 pip，以及 engine 目录内对应系统的 sd-server 和运行库。首次缺少 Python 依赖时，启动器会安装到本地 .packages。跨系统版本未经实机验证。

## 页面操作

- 每位默认生成 1 张，默认选取 1 张参考，按需要可改到 3 张。优先选择主目录中的精一、精零、默认、精二立绘。修改 prompts.json 可自定义服装、动作、表情、视角和背景。指定张数是生成数量，最终入库数取决于审核结果。
- 默认批次编号 42。保持输入、权重、生成设置和批次编号不变，再按 Start 会复用已完成的图片并重新审核。想生成另一批请更换批次编号。Turbo 使用 8 步。默认标准版使用 20 步。
- 暂停会在安全的处理边界生效，已发送的单张推理可能先完成。继续会恢复处理。停止会结束当前工作流，保留处理完成的图片和缓存。关闭网页不等于停止任务，重新双击可回到监控页。结束使用时点击「退出服务」。
- 原始 input 只读。标准化副本写入 references_1024，图片统一为 **1024 × 1024 PNG**，等比缩放，居中补透明边或白边。Qwen 输入、请求尺寸、生成结果及交付图片均为 1024 方图。检测器和 CCIP 内部会分别转换成模型要求的张量大小。
- 所有生成图保存在 incoming。审核记录保存在 state/latest.csv 和 state/latest.json，页面可下载。中断时已入库的图片仍保留。dataset 是累计训练集。拒绝或撤销已通过项时，对应的程序生成副本移到 state/withdrawn。手动修改过的副本不会被覆盖。

## 一致性与标注

同一份 input 用于建库和校准。程序对有效立绘轮流留出，排除当前图和同一皮肤的多形态图片，比较头部、半身、全身和两种组合。移除该身份的所有参考还会得到模拟库外样本。只有一组有效立绘的干员保留在图库中，不计算其跨造型命中率。坏图、空目录与无效参考会跳过。只有检测异常参考可用的干员保留一张用于生图，结果交人工判断。

自动审核采用目标排名、CCIP 差异上限、前两名差值及人物检测结果。符合校准条件时使用拟合规则。样本不足时使用 CCIP 参考阈值和均衡权重，只有一位干员时无法比较其他身份，仅按距离与检测情况初筛。距离不是概率，校准命中率不能代表生成图片精确率。应先抽查换装、侧脸和容易混淆的干员。文件去重以 SHA-256 为依据。

每行标注包含 file、character_id、width、height、sha256、source_sha256、verified_by 和 generated_with 等字段。requested_tags_unverified 是期望的动作、服装等提示词，未对这些属性做独立识别。身份训练可直接读取 file 和 character_id。

## 组件说明

- workflow.py 负责调度和监控，generate.py 规划提示词，local_qwen.py 对接本机推理，vision.py 和 pipeline.py 处理图像、校准、审核及入库，app.py 与 index.html 提供本地网页。
- [CCIP 权重与评测](https://huggingface.co/deepghs/ccip_onnx)、[头部检测](https://huggingface.co/deepghs/anime_head_detection)、[人物检测](https://huggingface.co/deepghs/anime_person_detection) 和 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) 保留各自许可。运行库许可与声明见 engine 下的文本文件、runtime/LICENSE.txt 和 runtime/vendor 中的包及 dist-info。
