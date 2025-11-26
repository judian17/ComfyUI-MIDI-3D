[简体中文](README-zh.md)

This node is a partial implementation of the [MIDI-3D](https://github.com/VAST-AI-Research/MIDI-3D) project for ComfyUI. Due to the high configuration requirements of mvadapter, my setup cannot successfully run and debug the code to ensure it is error-free. Therefore, the original project's feature of using mvadapter to generate multi-view images has not been implemented. However, the functionality for generating multi-view normal maps, depth maps, etc., as well as the texture baking node, are retained. You can try using models like nano banana or qwen edit to generate multi-view images and then perform texture baking. Alternatively, you can use the official mvadapter node [ComfyUI-MVAdapter](https://github.com/huanngzh/ComfyUI-MVAdapter).

## Installation

1.  First, clone this project using git:
    ```bash
    cd custom_nodes
    git clone https://github.com/judian17/ComfyUI-MIDI-3D
    cd ComfyUI-MIDI-3D
    ```
2.  Install dependencies:
    ```bash
    python -m pip install -r requirements.txt
    ```
3.  Install pytorch3d
    Ensure you have torch and triton(for Windows, use `pip install triton-windows`) installed  and have a compilation environment (CUDA Toolkit and VS Builder in Windows or gcc & g++ ≥ 4.9 in Linux).
    ```bash
    git clone https://github.com/facebookresearch/pytorch3d.git
    cd pytorch3d
    pip install -e .
    ```
4.  Install nvdiffrast
    ```bash
    git clone https://github.com/NVlabs/nvdiffrast.git
    cd nvdiffrast
    pip install -e .
    ```

## Model Download

Download the [MIDI-3D](https://huggingface.co/VAST-AI/MIDI-3D) models to `comfyui/models` in the following structure:

```
comfyui
--models
----MIDI-3D
------feature_extractor_1
......
------vae
------model_index.json
```

If you want to try texture baking, you can download [big-lama](https://huggingface.co/fashn-ai/LaMa/blob/main/big-lama.pt) and [RealESRGAN_x2plus](https://huggingface.co/dtarnow/UPscaler/blob/main/RealESRGAN_x2plus.pth) to `ComfyUI\models\MV-Adapter\checkpoints\`.

## Usage

### Model Generation:

![example1.png](assets/example_node/example1.png)

You can use the [ComfyUI-multiple-inputs](https://github.com/judian17/ComfyUI-multiple-inputs) node to generate the required multi-color mask composition image.
![example3.png](assets/example_node/example3.png)

### Six-View Model Generation

![example2.png](assets/example_node/example2.png)

### Texture Baking (requires other methods to generate the surface from six views.Here a diagram is used as an example)

![example4.png](assets/example_node/example4.png)

### New view generation (qwen image edit 2509 + controlnet + LORA: dx8152/Qwen-Edit-2509-Multiple-angles)

![example5.png](assets/example_node/example5.png)

## Parameter Description:

### MIDI-3D Geometry Sampler:

| Parameter              | Description (English)                                                               |
| ---------------------- | ----------------------------------------------------------------------------------- |
| `image`                | Input RGB image of the object.                                                      |
| `seg_image`            | Input binary mask of the object.                                                    |
| `seed`                 | Random seed for generation consistency.                                             |
| `steps`                | Sampling steps (default 35). Higher values may improve quality but take longer.     |
| `cfg`                  | Classifier-Free Guidance scale. Controls how closely the generation follows the prompt/image. |
| `octree_depth`         | Geometry Resolution. 8 = 256³ (Standard), 7 = 128³ (Low Res/Fast). Use 7 if OOM.    |
| `chunk_size`           | VAE decoding batch size. Lower values (e.g., 1024) save VRAM but decode slower.      |
| `vae_precision`        | Precision for VAE decoding. "fp16" is faster and uses less VRAM.                    |
| `vae_slicing`          | Enable VAE slicing optimization to drastically reduce peak VRAM usage.              |
| `do_image_padding`     | Automatically pad input image to prevent edge clipping.                             |
| `offload_after_gen`    | Offload model to CPU after generation to free up VRAM for subsequent nodes.         |

### MIDI-3D Instance Cropper:

| Parameter            | Description (English)                                    |
| -------------------- | -------------------------------------------------------- |
| `padding`            | Pixels to expand around the bounding box.                |
| `resize_to_square`   | Resize the cropped image to a square ratio (useful for SD). |
| `apply_mask`         | Remove background using the mask (output RGBA).          |

### MIDI-3D Renderer:

| Parameter              | Description (English)                                                               |
| ---------------------- | ----------------------------------------------------------------------------------- |
| `glb_path`             | Path to the generated .glb file (from Sampler).                                     |
| `render_resolution`    | Resolution of the output grid images.                                               |
| `lineart_threshold`    | Sensitivity for lineart extraction. Lower = more lines.                             |
| `camera_azimuth`       | Rigid Rotation (Horizontal). 0° = Front View. Rotates the object counter-clockwise. |
| `camera_elevation`     | Rigid Rotation (Vertical). 90° = Level View, 45° = High Angle (Looking down).       |

**Outputs:**

*   `rgb_grids`: Lit Clay view.
*   `depth_grids`: Depth map (for ControlNet Depth).
*   `normal_grids`: Normal map (for ControlNet Normal).
*   `lineart_grids`: Outline map (for ControlNet Lineart/Canny).
*   `mask_grids`: Silhouette mask (for Baker).

### MIDI-3D Texture Baker：

| Parameter            | Description (English)                                                               |
| -------------------- | ----------------------------------------------------------------------------------- |
| `mv_grids`           | Input 6-view grid image (generated by SD/ControlNet).                               |
| `mv_masks` (Optional) | Input Mask. Highest priority. Used to remove background from input images.          |
| `use_upscaler`       | Upscale texture using RealESRGAN before projection.                                 |
| `use_lama`           | Use LaMa model to inpaint unprojected gaps (occluded areas).                        |
| `texture_scale`      | Zoom In Factor. Scales up input image (e.g., 1.05) to fix white edge artifacts.     |
| `camera_azimuth`     | Must match Renderer. Ensures projection aligns with the rendered angle.             |
| `camera_elevation`   | Must match Renderer.                                                                |

#### Baker Node Input Logic

The baker determines valid texture areas in this order:

1.  **Priority 1: `mv_masks` Input**
    If connected, strictly uses this mask to cut out the object.
2.  **Priority 2: Alpha Channel**
    If `mv_grids` is RGBA, uses the Alpha channel transparency.
3.  **Priority 3: Full Image**
    If neither exists, projects the entire image (including white background).

## Additional Notes:

This node was written with the help of Gemini, and I have not systematically studied Python. Therefore, the code has many issues, and I was unable to reproduce the mvadapter-related logic. I originally intended to use this node myself or share it with friends because it is not well-written. However, considering that someone in the community might find it useful, I decided to upload it. Therefore, contributions to this repository are welcome!

Additionally, since installing pytorch3d and nvdiffrast can be troublesome, I hope that those who successfully install them can use the following commands to compile a wheel file for the community. Thank you very much.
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
The whl file is in the newly generated `dist` folder.
