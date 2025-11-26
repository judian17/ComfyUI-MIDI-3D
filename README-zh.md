此节点为[MIDI-3D](https://github.com/VAST-AI-Research/MIDI-3D)项目的comfyui部分实现。因mvadapter需要的配置过高，我的配置无法成功运行并调试代码是否没有问题，因此未实现原项目这部分使用mvadapter生成多视图的功能，但是保留了生成多视图法线图、深度图等功能以及纹理烘焙节点，可以尝试使用nano banana、qwen edit等模型生成多视图再进行纹理烘焙。或者使用mvadapter官方提供的节点[ComfyUI-MVAdapter](https://github.com/huanngzh/ComfyUI-MVAdapter)

## 安装

1.  先使用git 下载本项目
    ```bash
    cd custom_nodes
    git clone https://github.com/judian17/ComfyUI-MIDI-3D
    cd ComfyUI-MIDI-3D
    ```
2.  安装依赖：
    ```bash
    python -m pip install -r requirements.txt
    ```
3.  安装pytorch3d
    确保安装了torch，triton(windows使用pip install triton-windows 安装triton-windows)并具备编译环境（cudatoolkit and VS builder in Windows or gcc & g++ ≥ 4.9 in linux）
    ```bash
    git clone https://github.com/facebookresearch/pytorch3d.git
    cd pytorch3d
    pip install -e .
    ```
4.  安装nvdiffrast
    ```bash
    git clone https://github.com/NVlabs/nvdiffrast.git
    cd nvdiffrast
    pip install -e .
    ```

## 模型下载

将[MIDI-3D](https://huggingface.co/VAST-AI/MIDI-3D) 下载到comfyui/nodels中，格式为：

```
comfyui
--models
----MIDI-3D
------feature_extractor_1
......
------vae
------model_index.json
```

如果想尝试纹理烘焙，可以下载[big-lama](https://huggingface.co/fashn-ai/LaMa/blob/main/big-lama.pt)和[RealESRGAN_x2plus](https://huggingface.co/dtarnow/UPscaler/blob/main/RealESRGAN_x2plus.pth)于`ComfyUI\models\MV-Adapter\checkpoints\`

## 使用

### 模型生成：

![example1.png](assets/example_node/example1.png)

其中，可以使用此多遮罩至图像节点[ComfyUI-multiple-inputs](https://github.com/judian17/ComfyUI-multiple-inputs)生成所需的不同颜色的遮罩组合图。
![example3.png](assets/example_node/example3.png)

### 模型六视角生成

![example2.png](assets/example_node/example2.png)

### 模纹理烘焙（需借助其他方法，通过六视图生成表面,此处以法线图举例）

![example4.png](assets/example_node/example4.png)

### 新视角生成（qwen image edit 2509 + controlnet + LORA: dx8152/Qwen-Edit-2509-Multiple-angles）

![example5.png](assets/example_node/example5.png)

## 参数说明：

### MIDI-3D Geometry Sampler：

| 参数         | 说明 (中文)                                                                        |
| ---------------------- | ----------------------------------------------------------------------------------- |
| `image`                | 输入的物体 RGB 图像。                                                              |
| `seg_image`            | 输入的物体遮罩（二值图）。                                                         |
| `seed`                 | 随机种子，固定后可复现生成结果。                                                   |
| `steps`                | 采样步数（默认35）。数值越高理论质量越好，但速度越慢。                             |
| `cfg`                  | 提示词相关性。控制生成结果对输入图像的忠实程度。                                   |
| `octree_depth`         | 几何分辨率。8 代表标准精度（256³），7 代表低精度（128³）。显存不足请设为 7。      |
| `chunk_size`           | VAE 解码块大小。典型的“时间换空间”参数。数值越小越省显存，但解码速度越慢。       |
| `vae_precision`        "VAE 解码精度。""fp16"" 更快且省显存。"                                           |
| `vae_slicing`          | 开启 VAE 切片优化。极大降低显存峰值，防止生成大模型时崩溃。                        |
| `do_image_padding`     | 自动填充图像边缘，防止物体贴边导致生成不完整。                                     |
| `offload_after_gen`     | 生成结束后将模型卸载到 CPU，为后续渲染/烘焙腾出显存。                              |

### MIDI-3D Instance Cropper：

| 参数       | 说明 (中文)                                                  |
| -------------------- | -------------------------------------------------------- |
| `padding`            | 在物体边界框周围扩充的像素量。                               |
| `resize_to_square`   | 将裁剪后的图片强制调整为正方形（适合 SD 模型输入）。         |
| `apply_mask`         | 使用遮罩去除背景（输出带透明通道的 RGBA 图像）。             |

### MIDI-3D Renderer：

| 参数         | 说明 (中文)                                                              |
| ---------------------- |  ------------------------------------------------------------------------ |
| `glb_path`             | 输入的模型路径（来自 Sampler 节点）。                                    |
| `render_resolution`    | 渲染输出的分辨率。                                                       |
| `lineart_threshold`    |  线稿提取的灵敏度。数值越小线条越密，数值越大线条越简略。                 |
| `camera_azimuth`       | 水平旋转。0度对应正前方。逆时针旋转模型（或旋转相机架）。                |
| `camera_elevation`     | 俯仰角度。90度为水平视角，45度为俯视（从上往下看），0度为顶视。           |

**Outputs / 输出:**

*   `rgb_grids`: Lit Clay view (白模素描预览).
*   `depth_grids`: Depth map (for ControlNet Depth).
*   `normal_grids`: Normal map (for ControlNet Normal).
*   `lineart_grids`: Outline map (for ControlNet Lineart/Canny).
*   `mask_grids`: Silhouette mask (for Baker).

### MIDI-3D Texture Baker：

| 参数       | 说明 (中文)                                                              |
| -------------------- | ------------------------------------------------------------------------ |
| `mv_grids`           | 输入的 6 视图拼接图（由 SD/ControlNet 生成）。                           |
| `mv_masks` (Optional) | 输入遮罩（可选）。优先级最高。用于精确去除生成图的背景（推荐接 SAM2）。 |
| `use_upscaler`       | 投影前使用 RealESRGAN 对纹理进行超分放大。                               |
| `use_lama`           |  使用 LaMa 模型自动填补未被投影覆盖的空隙/死角。                          |
| `texture_scale`      |  纹理缩放。将输入图像轻微放大（如设为 1.05），用于覆盖模型边缘的白边。    |
| `camera_azimuth`     | 必须与 Renderer 保持一致。确保投影角度与渲染角度对齐。                   |
| `camera_elevation`   | 必须与 Renderer 保持一致。                                               |

#### Baker Node Input Logic (烘焙节点输入逻辑)

The baker determines valid texture areas in this order: 烘焙器按以下优先级确定哪些像素是有效的纹理：

1.  **Priority 1: `mv_masks` Input**
    If connected, strictly uses this mask to cut out the object.
    若连接了该输入，严格使用此遮罩扣取物体。
2.  **Priority 2: Alpha Channel**
    If `mv_grids` is RGBA, uses the Alpha channel transparency.
    若输入图像是 RGBA 格式，使用自带的 Alpha 通道作为遮罩。
3.  **Priority 3: Full Image**
    If neither exists, projects the entire image (including white background).
    若以上都没有，则投影整张图片（包含背景白底）。

## 补充说明：

此节点为我利用gemini编写，我本人没有系统性学习过python，因此代码存在许多问题，且没能复现mvadapter相关逻辑。我本仅想自己使用或分享给朋友使用，因为此节点写的并不好。但考虑到社区也许会有人用得上，故上传到社区。因此，欢迎任何人对本仓库的贡献！

另外，由于pytorch 3d 与nvdiffrast安装比较麻烦，希望安装成功的人可以使用如下命令编译一份whl文件供社区使用，非常感谢。
```bash
python -m pip install build wheel
```
**nvdiffrast**

```bash
git clone https://github.com/NVlabs/nvdiffrast.git 
cd nvdiffrast
python -m pip install . --no-build-isolation
```

**pytorch3d**

```bash
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
python -m pip install . --no-build-isolation
```
whl文件在新生成的dist文件夹中。
