import os
import sys
import gc
import torch
import torch.nn as nn
import folder_paths
import numpy as np
import types
from PIL import Image, ImageOps
from tqdm.auto import tqdm 
from huggingface_hub import snapshot_download, hf_hub_download
from diffusers.models.autoencoders.vae import DecoderOutput
from comfy.utils import ProgressBar
import comfy.model_management

# 尝试导入项目依赖
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

print("----------------------------------------------------------")
print("[MIDI-3D] Loading Nodes... (Full Suite + Geometry Optimizations)")
print("----------------------------------------------------------")

# 导入 MIDI-3D 依赖
try:
    from midi.pipelines.pipeline_midi import MIDIPipeline
    from scripts.inference_midi import run_midi
    import scripts.inference_midi
    
    # 【关键修复】给 Pipeline 打补丁，定义显存卸载顺序
    # 这告诉 Diffusers：按顺序加载这些模块，用完立刻踢回内存
    MIDIPipeline.model_cpu_offload_seq = "image_encoder_1->image_encoder_2->transformer->vae"
    print("[MIDI-3D] Patched MIDIPipeline with cpu_offload_seq.")
    
except ImportError as e:
    print(f"[MIDI-3D] Error importing MIDI-3D core: {e}")

# 导入 MV-Adapter 工具依赖 (仅保留 Utils)
try:
    # ❌ 已移除 Pipelines (SDXL/SD)
    
    # ✅ 保留渲染、网格处理、投影工具
    from mvadapter.utils.mesh_utils import load_mesh, replace_mesh_texture_and_save
    from mvadapter.utils.mesh_utils.mesh_process import process_raw
    from mvadapter.utils.mesh_utils.camera import get_orthogonal_camera
    from mvadapter.utils.mesh_utils.projection import CameraProjection
    from mvadapter.utils.mesh_utils.smart_paint import SmartPainter
    
    # ✅ 保留图像工具
    from mvadapter.utils import image_to_tensor, tensor_to_image, make_image_grid
    import trimesh
    
except ImportError as e:
    print(f"[MIDI-3D] MV-Adapter Utils Import Warning: {e}")
    print("   Note: Ensure 'nvdiffrast', 'pymeshlab', 'open3d' are installed for baking/rendering.")

# 注册模型路径
folder_paths.add_model_folder_path("midi_3d", os.path.join(folder_paths.models_dir, "MIDI-3D"))

# ==============================================================================
# 工具函数
# ==============================================================================
def tensor2pil(image):
    return Image.fromarray(np.clip(255. * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))

def cleanup_memory(obj_to_offload=None):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # 优先尝试卸载传入的对象
    if obj_to_offload is not None:
        if hasattr(obj_to_offload, "maybe_free_model_hooks"):
            obj_to_offload.maybe_free_model_hooks()
        try:
            obj_to_offload.to("cpu")
        except: pass
    
    # ComfyUI 管理清理
    comfy.model_management.soft_empty_cache()
    
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def get_auto_increment_path(filename_prefix, extension=".glb"):
    import re
    output_dir = folder_paths.get_output_directory()
    
    # 处理子文件夹 (例如 prefix 是 "MIDI3D/result")
    subfolder = os.path.dirname(filename_prefix)
    base_name = os.path.basename(filename_prefix)
    full_output_dir = os.path.join(output_dir, subfolder)
    
    # 如果文件夹不存在，创建它
    if not os.path.exists(full_output_dir):
        os.makedirs(full_output_dir)
        
    # 正则表达式匹配: base_name_00001.glb
    # re.escape 确保 base_name 中的特殊字符不破坏正则
    regex = re.compile(rf"^{re.escape(base_name)}_(\d+){re.escape(extension)}$")
    
    max_idx = 0
    try:
        files = os.listdir(full_output_dir)
    except:
        files = []

    for f in files:
        match = regex.match(f)
        if match:
            try:
                max_idx = max(max_idx, int(match.group(1)))
            except ValueError:
                pass
    
    # 生成新文件名: result_00001.glb
    new_filename = f"{base_name}_{max_idx+1:05d}{extension}"
    return os.path.join(full_output_dir, new_filename)

def calculate_six_views(user_azimuth, user_elevation):
    """
    根据用户定义的“主视角”，计算刚体旋转后的六个正交视角参数。
    校准: 用户输入 0 度对应模型的“正前方” (-Y轴方向)。
    """
    import numpy as np
    
    # --- 1. 定义局部坐标系下的 6 个标准视角向量 ---
    # 基础 Front 在 +X (Azimuth 0)。
    local_vectors = np.array([
        [1, 0, 0],   # Front (+X)
        [0, 1, 0],   # Left  (+Y)
        [-1, 0, 0],  # Back  (-X)
        [0, -1, 0],  # Right (-Y)
        [0, 0, 1],   # Top
        [0, 0, -1]   # Bottom
    ])
    
    # --- 2. 构建旋转矩阵 ---
    
    # 【核心校准】: 用户输入 0 度时，我们需要它实际上指向 270 度 (-Y)
    # 所以 offset = 270
    calibrated_azimuth = user_azimuth + 270.0
    az_rad = np.deg2rad(calibrated_azimuth)
    
    # Elevation: 用户 90=平(Pitch 0), 45=俯(Pitch 45)
    pitch_deg = 90 - user_elevation
    pitch_rad = np.deg2rad(pitch_deg)
    
    # Rz (Yaw/Azimuth)
    Rz = np.array([
        [np.cos(az_rad), -np.sin(az_rad), 0],
        [np.sin(az_rad), np.cos(az_rad), 0],
        [0, 0, 1]
    ])
    
    # Ry (Pitch/Elevation) - 绕局部 Y 轴转
    Ry = np.array([
        [np.cos(pitch_rad), 0, -np.sin(pitch_rad)],
        [0, 1, 0],
        [np.sin(pitch_rad), 0, np.cos(pitch_rad)]
    ])
    
    # 组合旋转
    R = Rz @ Ry
    
    # --- 3. 应用旋转 ---
    global_vectors = (R @ local_vectors.T).T
    
    # --- 4. 反解回 camera.py 参数 ---
    final_azimuths = []
    final_elevations = []
    
    for v in global_vectors:
        x, y, z = v
        # Elevation
        el_rad = np.arcsin(np.clip(z, -1.0, 1.0))
        el_deg = np.rad2deg(el_rad)
        # Azimuth
        az_rad_res = np.arctan2(y, x)
        az_deg = np.rad2deg(az_rad_res)
        if az_deg < 0: az_deg += 360.0
        
        final_elevations.append(el_deg)
        final_azimuths.append(az_deg)
        
    return final_azimuths, final_elevations

# ==============================================================================
# Monkey Patch: 修复遮罩噪点/半透明导致的显存爆炸 (优化版)
# ==============================================================================
# 保存原版函数（以防万一）
if hasattr(scripts.inference_midi, "split_rgb_mask") and not hasattr(scripts.inference_midi, "_original_split_rgb_mask"):
    scripts.inference_midi._original_split_rgb_mask = scripts.inference_midi.split_rgb_mask

def robust_split_rgb_mask(rgb_image, seg_image, min_pixels=64, quantization_step=10):
    """
    增强版分割函数 V2：
    1. [新] 颜色量化：将相近的半透明颜色合并为主体颜色（解决边缘被丢弃的问题）。
    2. 噪点过滤：过滤掉像素数过少的残留噪点（解决显存爆炸）。
    """
    if isinstance(rgb_image, str): rgb_image = Image.open(rgb_image)
    if isinstance(seg_image, str): seg_image = Image.open(seg_image)
    
    rgb_image = rgb_image.convert("RGB")
    # 1. 转为灰度
    seg_image = seg_image.convert("L")
    rgb_array = np.array(rgb_image)
    seg_array = np.array(seg_image)

    # 2. [核心升级] 颜色量化 (Color Quantization)
    if quantization_step > 1:
        # 先做除法取整，再乘回去
        seg_array = (seg_array // quantization_step) * quantization_step

    # 3. 获取所有 ID
    label_ids = np.unique(seg_array)
    label_ids = label_ids[label_ids > 0] # 排除背景

    instance_rgbs, instance_masks, scene_rgbs = [], [], []
    valid_count = 0
    ignored_count = 0

    for segment_id in sorted(label_ids):
        mask_bool = (seg_array == segment_id)
        pixel_count = np.sum(mask_bool)
        
        # 4. 二次过滤：即使量化后，如果是极小的噪点块，依然丢弃
        if pixel_count < min_pixels:
            ignored_count += 1
            continue
            
        valid_count += 1
        
        # 构造输出
        white_background = np.ones_like(rgb_array) * 255
        mask = np.zeros_like(seg_array, dtype=np.uint8)
        mask[mask_bool] = 255
        
        segment_rgb = white_background.copy()
        # 只抠出 Mask 区域的颜色
        segment_rgb[mask == 255] = rgb_array[mask == 255]

        instance_rgbs.append(Image.fromarray(segment_rgb))
        instance_masks.append(Image.fromarray(mask))
        scene_rgbs.append(rgb_image)

    print(f"[MIDI-3D] Mask Analysis (Quantized): Found {len(label_ids)}, Kept {valid_count}, Ignored {ignored_count}.")
    
    # 兜底逻辑
    if valid_count == 0 and len(label_ids) > 0:
        print("[Warning] Filter too aggressive, reverting to raw split.")
        return scripts.inference_midi._original_split_rgb_mask(rgb_image, seg_image)

    return instance_rgbs, instance_masks, scene_rgbs

# 应用补丁
scripts.inference_midi.split_rgb_mask = robust_split_rgb_mask
print("[MIDI-3D] Applied robust mask splitting patch (Quantization + Denoise).")

# ==============================================================================
# VAE Patch Components (SafeLinear Fix)
# ==============================================================================
class SafeLinear(nn.Module):
    def __init__(self, original_linear):
        super().__init__()
        self.linear = original_linear
    
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.linear, name)

    def forward(self, x):
        weight_dtype = self.linear.weight.dtype
        if x.dtype != weight_dtype:
            x = x.to(dtype=weight_dtype)
        return self.linear(x)

def custom_vae_decode_loop(self, z, sampled_points, num_chunks=4096, to_cpu=True, return_dict=True):
    target_dtype = self.post_quant.weight.dtype
    if z.dtype != target_dtype: z = z.to(dtype=target_dtype)
    if sampled_points.dtype != target_dtype: sampled_points = sampled_points.to(dtype=target_dtype)

    xyz_samples = sampled_points
    z = self.post_quant(z)
    
    num_points = xyz_samples.shape[1]
    kv_cache = None
    dec = []
    
    desc = f"[MIDI-3D] VAE Decoding ({num_points} pts)"
    with torch.autocast(device_type="cuda", enabled=False):
        iterator = range(0, num_points, num_chunks)
        for i in tqdm(iterator, desc=desc, leave=False):
            queries = xyz_samples[:, i : i + num_chunks, :].to(z.device, dtype=z.dtype)
            queries = self.embedder(queries)
            z_, kv_cache = self.decoder(z, queries, kv_cache)
            res = z_ if not to_cpu else z_.cpu()
            dec.append(res)
            if i % 10 == 0: torch.cuda.empty_cache()

    z = torch.cat(dec, dim=1)
    if not return_dict: return (z,)
    return DecoderOutput(sample=z)

# ==============================================================================
# Node 1: MIDI-3D Loader
# ==============================================================================
class MIDI3DLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "load_device": (["cpu", "cuda"], {"default": "cpu"}), 
                "dtype": (["fp16", "bf16", "fp32"], {"default": "fp16"}),
            }
        }
    RETURN_TYPES = ("MIDI_PIPE",)
    RETURN_NAMES = ("midi_pipe",)
    FUNCTION = "load_model"
    CATEGORY = "MIDI-3D"

    def load_model(self, load_device, dtype):
        model_path = os.path.join(folder_paths.models_dir, "MIDI-3D")
        repo_id = "VAST-AI/MIDI-3D"
        if not os.path.exists(os.path.join(model_path, "model_index.json")):
            snapshot_download(repo_id=repo_id, local_dir=model_path)
        
        torch_dtype = torch.float16
        if dtype == "fp32": torch_dtype = torch.float32
        elif dtype == "bf16": torch_dtype = torch.bfloat16

        print(f"[MIDI-3D] Loading Pipeline with {dtype}...")
        pipe = MIDIPipeline.from_pretrained(model_path, torch_dtype=torch_dtype)
        pipe.init_custom_adapter(set_self_attn_module_names=["blocks.8", "blocks.9", "blocks.10", "blocks.11", "blocks.12"])
        
        if load_device == "cuda": 
            pipe = pipe.to("cuda")
        
        return (pipe,)

# ==============================================================================
# Node 2: MIDI-3D Sampler (Optimized)
# ==============================================================================
class MIDI3DSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "midi_pipe": ("MIDI_PIPE",),
                "image": ("IMAGE",),     
                "seg_image": ("IMAGE",), 
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 35, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "octree_depth": ("INT", {"default": 8, "min": 6, "max": 10, "step": 1, "tooltip": "8=Standard(256), 7=Low(128)"}),
                "chunk_size": ("INT", {"default": 4096, "min": 512, "max": 65536, "step": 512}),
                "vae_precision": (["fp32", "fp16", "bf16"], {"default": "fp32"}),
                "do_image_padding": ("BOOLEAN", {"default": False}),
                "vae_slicing": ("BOOLEAN", {"default": False}),
                "batch_size": ("INT", {"default": 0, "min": 0, "max": 16}),
                "offload_after_gen": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "filename_prefix": ("STRING", {"default": "MIDI3D/result"}),
            }
        }
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    OUTPUT_NODE = True
    FUNCTION = "run_inference"
    CATEGORY = "MIDI-3D"

    def run_inference(self, midi_pipe, image, seg_image, seed, steps, cfg, octree_depth, chunk_size, vae_precision, vae_slicing, do_image_padding, batch_size, offload_after_gen, filename_prefix="MIDI3D/result"):
        import types
        from scripts.inference_midi import preprocess_image
        from midi.utils.smoothing import smooth_gpu
        from skimage import measure
        import trimesh

        device = "cuda" if torch.cuda.is_available() else "cpu"
        pil_rgb = tensor2pil(image[0])
        pil_seg = tensor2pil(seg_image[0])

        print(f"[MIDI-3D] Setup Pipeline...")
        
        # 1. Pipeline Cleanup
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        torch.cuda.empty_cache()
        
        # 2. One-time Optimization Setup (防止重复挂载 Hook)
        # 我们给 pipe 打一个标记 _is_optimized，确保只初始化一次
        if not getattr(midi_pipe, "_is_optimized", False):
            try:
                print("[MIDI-3D] Applying one-time optimizations (Offload & Slicing)...")
                midi_pipe.enable_model_cpu_offload()
                # 尝试开启 xformers
                try: midi_pipe.enable_xformers_memory_efficient_attention()
                except: midi_pipe.enable_attention_slicing(slice_size="auto")
                midi_pipe._is_optimized = True
            except Exception as e:
                print(f"[Warning] Auto Offload failed: {e}. Falling back to Manual Mode.")
                midi_pipe = midi_pipe.to(device)

        # 3. Dynamic Toggle (这个可以每次变)
        if vae_slicing: midi_pipe.enable_vae_slicing()
        else: midi_pipe.disable_vae_slicing()

        # 4. VAE Precision & SafeLinear (只做一次)
        vae_dtype = torch.float32
        if vae_precision == "fp16": vae_dtype = torch.float16
        elif vae_precision == "bf16": vae_dtype = torch.bfloat16
        
        midi_pipe.vae = midi_pipe.vae.to(dtype=vae_dtype)
        if not isinstance(midi_pipe.vae.post_quant, SafeLinear):
            midi_pipe.vae.post_quant = SafeLinear(midi_pipe.vae.post_quant)

        # ============================================================
        # Monkey Patching (关键修复：每次运行前备份，运行后还原)
        # ============================================================
        
        # A. 备份原始方法 (如果还没备份过)
        if not hasattr(midi_pipe.vae, "_original_decode_entry"):
            midi_pipe.vae._original_decode_entry = midi_pipe.vae.decode
        if not hasattr(midi_pipe, "_original_decode_latents"):
            midi_pipe._original_decode_latents = midi_pipe.decode_latents
            
        real_original_decode = midi_pipe.vae._original_decode_entry
        real_original_decode_latents = midi_pipe._original_decode_latents

        # B. 定义 Patch 方法
        # Patch 1: VAE Custom Loop
        midi_pipe.vae._decode = types.MethodType(custom_vae_decode_loop, midi_pipe.vae)
        def patched_decode_entry(z, *args, **kwargs):
            kwargs['to_cpu'] = True
            kwargs['num_chunks'] = chunk_size
            return real_original_decode(z, *args, **kwargs)
        
        # Patch 2: Octree Depth Injection
        def patched_decode_latents(*args, **kwargs):
            kwargs['octree_depth'] = octree_depth
            return real_original_decode_latents(*args, **kwargs)

        # C. 应用 Patch
        midi_pipe.vae.decode = patched_decode_entry
        midi_pipe.decode_latents = patched_decode_latents

        # 输出路径
        output_path = get_auto_increment_path(filename_prefix, ".glb")
        print(f"[MIDI-3D] Start Inference (Res: {octree_depth}, Batch: {batch_size})...")

        # 图像预处理
        if do_image_padding:
            pil_rgb, pil_seg = preprocess_image(pil_rgb, pil_seg)
        
        instance_rgbs, instance_masks, scene_rgbs = scripts.inference_midi.split_rgb_mask(pil_rgb, pil_seg)
        num_total = len(instance_rgbs)
        eff_bs = batch_size if batch_size > 0 else num_total
        final_meshes = []
        all_logits_data = []

        try:
            # --- Phase 1: GPU Inference ---
            print(f"[MIDI-3D] Phase 1: GPU Inference for {num_total} objects...")
            for i in range(0, num_total, eff_bs):
                end_idx = min(i + eff_bs, num_total)
                print(f"   > Batch {i}-{end_idx} (GPU)...")
                
                batch_instance = instance_rgbs[i:end_idx]
                batch_mask = instance_masks[i:end_idx]
                batch_scene = scene_rgbs[i:end_idx]
                
                generator = torch.Generator(device=device).manual_seed(seed)
                
                with torch.no_grad():
                    torch.cuda.empty_cache()
                    outputs = midi_pipe(
                        image=batch_instance,
                        mask=batch_mask,
                        image_scene=batch_scene,
                        attention_kwargs={"num_instances": len(batch_instance)},
                        num_inference_steps=steps,
                        guidance_scale=cfg,
                        decode_progressive=True,
                        return_dict=False,
                        generator=generator
                    )
                    
                    logits_list = outputs[0]
                    params_list = zip(*outputs[1:])
                    for logits, params in zip(logits_list, params_list):
                        all_logits_data.append((logits.cpu(), params))
                    del outputs
                    cleanup_memory()

            if offload_after_gen:
                 midi_pipe.maybe_free_model_hooks()
                 cleanup_memory()

            # --- Phase 2: CPU Geometry Extraction ---
            print(f"[MIDI-3D] Phase 2: Geometry Extraction...")
            for idx, (logits_cpu, params) in enumerate(all_logits_data):
                grid_size, bbox_size, bbox_min, bbox_max = params
                print(f"   > Mesh {idx+1}/{len(all_logits_data)}...")
                
                logits_gpu = logits_cpu.to(device)
                grid_logits = smooth_gpu(logits_gpu.view(grid_size), method="gaussian", sigma=1)
                logits_np = grid_logits.float().cpu().numpy()
                del logits_gpu, grid_logits
                
                vertices, faces, normals, _ = measure.marching_cubes(
                    logits_np, 0, method="lewiner"
                )
                vertices = vertices / grid_size * bbox_size + bbox_min
                mesh = trimesh.Trimesh(vertices.astype(np.float32), np.ascontiguousarray(faces))
                final_meshes.append(mesh)

            scene = trimesh.Scene(final_meshes)
            scene.export(output_path)
            print(f"[MIDI-3D] Saved to: {output_path}")

        except Exception as e:
            print(f"[MIDI-3D] Failed: {e}")
            raise e
        
        finally:
            # ============================================================
            # 【核心修复】还原环境 (Clean up Patches)
            # 无论成功还是失败，都必须把方法还原，防止下次运行时产生叠加效应
            # ============================================================
            print("[MIDI-3D] Restoring pipeline state...")
            midi_pipe.vae.decode = real_original_decode
            midi_pipe.decode_latents = real_original_decode_latents
            if hasattr(midi_pipe.vae, "_decode"):
                del midi_pipe.vae._decode # 删除动态绑定的方法
            
            if offload_after_gen:
                cleanup_memory()
            
        return (output_path,)

# ==============================================================================
# Node 3: Instance Cropper (Auto Background Removal)
# ==============================================================================
class MIDI3DInstanceCropper:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),      # 原图
                "seg_image": ("IMAGE",),  # 分割图
                "padding": ("INT", {"default": 0, "min": 0, "max": 512, "tooltip": "Expanding the bounding box"}),
                "resize_to_square": ("BOOLEAN", {"default": True, "tooltip": "Resize output to square ratio"}),
                "apply_mask": ("BOOLEAN", {"default": True, "tooltip": "Remove background using the segmentation mask"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("cropped_images", "cropped_masks", "count")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "crop_instances"
    CATEGORY = "MIDI-3D"

    def crop_instances(self, image, seg_image, padding, resize_to_square, apply_mask):
        # Preprocess
        pil_rgb = tensor2pil(image[0])
        pil_seg = tensor2pil(seg_image[0]).convert("L") # Ensure mask is grayscale
        
        rgb_np = np.array(pil_rgb)
        seg_np = np.array(pil_seg)

        instance_ids = np.unique(seg_np)
        instance_ids = instance_ids[instance_ids > 0] # Ignore background 0

        cropped_images_batch = []
        cropped_masks_batch = []

        print(f"[MIDI-3D] Cropping {len(instance_ids)} instances...")

        for inst_id in instance_ids:
            # 1. Create Binary Mask for current instance
            mask = (seg_np == inst_id).astype(np.uint8) * 255
            
            # 2. Find Bounding Box
            rows, cols = np.where(mask > 0)
            if len(rows) == 0 or len(cols) == 0:
                continue
            
            y_min, y_max = np.min(rows), np.max(rows)
            x_min, x_max = np.min(cols), np.max(cols)

            # 3. Apply Padding
            h, w = seg_np.shape
            y_min = max(0, y_min - padding)
            y_max = min(h, y_max + padding)
            x_min = max(0, x_min - padding)
            x_max = min(w, x_max + padding)

            # 4. Crop
            instance_crop_np = rgb_np[y_min:y_max, x_min:x_max]
            mask_crop_np = mask[y_min:y_max, x_min:x_max]
            
            pil_crop = Image.fromarray(instance_crop_np)
            pil_mask = Image.fromarray(mask_crop_np)

            # 5. Apply Mask (Background Removal)
            if apply_mask:
                # Add Alpha Channel
                pil_crop = pil_crop.convert("RGBA")
                # Put mask as alpha
                pil_crop.putalpha(pil_mask)

            # 6. Resize to Square (Optional)
            if resize_to_square:
                max_side = max(pil_crop.size)
                
                # Create base canvas
                # If RGBA (masked), make canvas transparent. If RGB, make it black.
                mode = "RGBA" if apply_mask else "RGB"
                bg_color = (0, 0, 0, 0) if apply_mask else (0, 0, 0)
                
                square_img = Image.new(mode, (max_side, max_side), bg_color)
                square_mask = Image.new("L", (max_side, max_side), 0)
                
                # Paste in center
                paste_x = (max_side - pil_crop.size[0]) // 2
                paste_y = (max_side - pil_crop.size[1]) // 2
                
                square_img.paste(pil_crop, (paste_x, paste_y))
                square_mask.paste(pil_mask, (paste_x, paste_y))
                
                pil_crop = square_img
                pil_mask = square_mask

            # 7. Convert to Tensor
            # Image: [1, H, W, C]
            img_tensor = torch.from_numpy(np.array(pil_crop).astype(np.float32) / 255.0).unsqueeze(0)
            # Mask: [1, H, W, 1] (Optional: some nodes expect 3 channels, but standard is 1)
            mask_tensor = torch.from_numpy(np.array(pil_mask).astype(np.float32) / 255.0).unsqueeze(0)
            
            cropped_images_batch.append(img_tensor)
            cropped_masks_batch.append(mask_tensor)

        return (cropped_images_batch, cropped_masks_batch, len(cropped_images_batch))
# ==============================================================================
# Node 4: Texture Baker (Linux Crash Fix: Force CUDA Context)
# ==============================================================================
class MIDI3DTextureBaker:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "glb_path": ("STRING", {"forceInput": True}),
                "mv_grids": ("IMAGE",), 
                "use_upscaler": ("BOOLEAN", {"default": True, "tooltip": "Upscale texture"}),
                "use_lama": ("BOOLEAN", {"default": True, "tooltip": "Use LaMa inpainting"}),
                "texture_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 1.5, "step": 0.01}),
                # 相机参数
                "camera_azimuth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 360.0, "step": 1.0}),
                "camera_elevation": ("FLOAT", {"default": 90.0, "min": 0.0, "max": 180.0, "step": 1.0}),
            },
            "optional": {
                "mv_masks": ("MASK",), 
                "filename_prefix": ("STRING", {"default": "MIDI3D/textured"}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("textured_glb_path",)
    OUTPUT_NODE = True
    INPUT_IS_LIST = True 
    
    FUNCTION = "bake"
    CATEGORY = "MIDI-3D"

    def bake(self, glb_path, mv_grids, use_upscaler, use_lama, texture_scale, camera_azimuth, camera_elevation, filename_prefix, mv_masks=None):
        import torch.nn.functional as F
        from torchvision.transforms.functional import center_crop
        
        # 硬编码参数 (与 Renderer 保持一致)
        FIXED_DISTANCE = 2.2
        FIXED_BOUNDS = 0.6

        current_glb_path = glb_path[0]
        current_use_upscaler = use_upscaler[0]
        current_use_lama = use_lama[0]
        current_scale = texture_scale[0]
        current_prefix = filename_prefix[0]
        
        azimuth = camera_azimuth[0]
        elevation = camera_elevation[0]
        
        current_masks = None
        if mv_masks is not None:
            current_masks = mv_masks
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # --- Patch start ---
        from mvadapter.utils.mesh_utils import NVDiffRastContextWrapper
        from mvadapter.utils.mesh_utils.projection import CameraProjection
        if not hasattr(NVDiffRastContextWrapper, "_original_init"):
            NVDiffRastContextWrapper._original_init = NVDiffRastContextWrapper.__init__
        def patched_nvd_init(self, device, context_type="gl"):
            NVDiffRastContextWrapper._original_init(self, device, context_type='cuda')
        NVDiffRastContextWrapper.__init__ = patched_nvd_init

        original_cam_init = CameraProjection.__init__
        def patched_cam_init(self, pb_backend, bg_remover, device, context_type="gl"):
            original_cam_init(self, "torch-native", bg_remover, device, context_type='cuda')
        CameraProjection.__init__ = patched_cam_init
        # --- Patch end ---

        from mvadapter.utils.mesh_utils.smart_paint import SmartPainter
        from mvadapter.utils.mesh_utils.mesh_process import process_raw
        from mvadapter.utils.mesh_utils import load_mesh, replace_mesh_texture_and_save, get_orthogonal_camera
        from mvadapter.utils import image_to_tensor, tensor_to_image
        from spandrel import ModelLoader 

        smart_painter = SmartPainter(device=device)
        
        ckpt_dir = os.path.join(folder_paths.models_dir, "MV-Adapter", "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        lama_path = os.path.join(ckpt_dir, "big-lama.pt")
        esrgan_path = os.path.join(ckpt_dir, "RealESRGAN_x2plus.pth")
        
        upscaler = None
        inpainter = None

        print(f"\n[MIDI-3D] --- Texture Baker Config ---")
        if current_use_upscaler and os.path.exists(esrgan_path):
             upscaler = ModelLoader().load_from_file(esrgan_path).to(device).eval().half()
             print(f"   > Upscaler: ENABLED")
        if current_use_lama and os.path.exists(lama_path):
             inpainter = ModelLoader().load_from_file(lama_path).to(device).eval()
             print(f"   > LaMa: ENABLED")
        
        print(f"   > Scale: {current_scale}")
        print(f"   > Cam: Az={azimuth}, El={elevation}")
        print(f"------------------------------------\n")

        scene = trimesh.load(current_glb_path, force="scene", process=False)
        meshes = list(scene.geometry.values())
        
        loop_len = len(meshes)
        if len(mv_grids) < loop_len: loop_len = len(mv_grids)
        if current_masks is not None and len(current_masks) < loop_len: loop_len = len(current_masks)
        
        meshes = meshes[:loop_len]
        mv_grids = mv_grids[:loop_len]
        if current_masks is not None: current_masks = current_masks[:loop_len]

        tmp_dir = os.path.join(folder_paths.get_temp_directory(), "midi_3d_bake")
        os.makedirs(tmp_dir, exist_ok=True)
        textured_scene = trimesh.Scene()
        
        print(f"[MIDI-3D] Baking textures for {len(meshes)} objects...")
        
        zip_iter = zip(meshes, mv_grids, current_masks) if current_masks is not None else zip(meshes, mv_grids, [None]*loop_len)

        for i, (mesh_obj, grid_tensor, mask_tensor_in) in enumerate(zip_iter):
            mesh_path = os.path.join(tmp_dir, f"bake_mesh_{i}.glb")
            mesh_obj.export(mesh_path)
            mesh_path_proc = os.path.join(tmp_dir, f"bake_mesh_{i}_proc.glb")
            
            process_raw(mesh_path, mesh_path_proc, preprocess=True, device=device)
            tmesh = load_mesh(mesh_path_proc, rescale=True, move_to_center=True, default_uv_size=4096, device=device)
            
            # 1. Images
            pil_grid = tensor2pil(grid_tensor)
            w, h = pil_grid.size
            view_w = w // 6
            images_pil = [pil_grid.crop((j*view_w, 0, (j+1)*view_w, h)) for j in range(6)]
            images_tensor = image_to_tensor(images_pil, device=device)
            
            # 2. Masks
            masks_tensor = None
            if mask_tensor_in is not None:
                pil_mask_grid = tensor2pil(mask_tensor_in).convert("L")
                if pil_mask_grid.size != pil_grid.size:
                    pil_mask_grid = pil_mask_grid.resize(pil_grid.size, Image.NEAREST)
                masks_pil = [pil_mask_grid.crop((j*view_w, 0, (j+1)*view_w, h)) for j in range(6)]
                masks_tensor = image_to_tensor(masks_pil, device=device)
                if masks_tensor.ndim == 3: masks_tensor = masks_tensor.unsqueeze(-1)
                elif masks_tensor.ndim == 4 and masks_tensor.shape[-1] == 3: masks_tensor = masks_tensor[..., 0:1]

            if masks_tensor is None:
                masks_tensor = torch.ones_like(images_tensor[..., 0:1])

            # 3. Upscale
            if upscaler is not None:
                with torch.no_grad():
                    images_tensor_up = upscaler(images_tensor.permute(0, 3, 1, 2).half()).float()
                    images_tensor = images_tensor_up.permute(0, 2, 3, 1).clamp(0, 1)
                    if masks_tensor is not None:
                        m_in = masks_tensor.permute(0, 3, 1, 2)
                        target_h, target_w = images_tensor.shape[1], images_tensor.shape[2]
                        m_up = F.interpolate(m_in, size=(target_h, target_w), mode='nearest')
                        masks_tensor = m_up.permute(0, 2, 3, 1)

            # 4. Texture Scale
            if current_scale > 1.0:
                x = images_tensor.permute(0, 3, 1, 2)
                m = masks_tensor.permute(0, 3, 1, 2)
                orig_h, orig_w = x.shape[2], x.shape[3]
                x = F.interpolate(x, scale_factor=current_scale, mode='bilinear', align_corners=False)
                m = F.interpolate(m, scale_factor=current_scale, mode='nearest')
                x = center_crop(x, [orig_h, orig_w])
                m = center_crop(m, [orig_h, orig_w])
                images_tensor = x.permute(0, 2, 3, 1)
                masks_tensor = m.permute(0, 2, 3, 1)

            # 5. Camera Setup
            final_azimuths, final_elevations = calculate_six_views(azimuth, elevation)

            cameras = get_orthogonal_camera(
                elevation_deg=final_elevations,
                distance=[FIXED_DISTANCE] * 6,
                left=-FIXED_BOUNDS, right=FIXED_BOUNDS, bottom=-FIXED_BOUNDS, top=FIXED_BOUNDS,
                azimuth_deg=final_azimuths,
                device=device,
            )
            
            # 6. Projection
            cam_proj_out = smart_painter.cam_proj(
                images_tensor, tmesh, cameras, 
                masks=masks_tensor,
                iou_rejection_threshold=0.0,
                from_scratch=True, poisson_blending=False,
                depth_grad_dilation=5, uv_exp_blend_alpha=3, uv_size=4096, return_dict=True
            )
            
            if cam_proj_out is None:
                print(f"[Error] Bake failed for object {i}: Projection returned None.")
                continue

            uv_proj, uv_valid_mask = cam_proj_out.uv_proj, cam_proj_out.uv_proj_mask
            
            if inpainter is not None:
                def inpaint_func_wrapper(img, mask):
                    with torch.no_grad(): return inpainter(img.to(torch.float32), mask.to(torch.float32))
                uv_proj, uv_valid_mask = smart_painter("rgb", tmesh, inpaint_func_wrapper, uv_proj, ~uv_valid_mask, min_rounds=4, max_rounds=8)
            
            out_mesh_path = os.path.join(tmp_dir, f"textured_{i}.glb")
            replace_mesh_texture_and_save(mesh_path_proc, out_mesh_path, texture=tensor_to_image(uv_proj), backend="gltflib")
            
            final_mesh = trimesh.load(out_mesh_path, process=False)
            textured_scene.add_geometry(final_mesh)
            cleanup_memory()

        final_path = get_auto_increment_path(current_prefix, "_baked.glb")
        textured_scene.export(final_path)
        print(f"[MIDI-3D] Baked scene saved to {final_path}")
        
        return (final_path,)


# ==============================================================================
# Node 6: MIDI-3D Renderer (Get Control Maps from GLB)
# ==============================================================================
class MIDI3DAllPassRenderer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "glb_path": ("STRING", {"forceInput": True}),
                "render_resolution": ("INT", {"default": 768, "min": 512, "max": 2048, "step": 64}),
                "lineart_threshold": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 2.0, "step": 0.1}),
                "camera_azimuth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 360.0, "step": 1.0, "tooltip": "0=Front, 90=Right"}),
                "camera_elevation": ("FLOAT", {"default": 90.0, "min": 0.0, "max": 180.0, "step": 1.0, "tooltip": "90=Level, 45=High Angle"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK") 
    RETURN_NAMES = ("rgb_grids", "depth_grids", "normal_grids", "pos_grids", "lineart_grids", "mask_grids")
    OUTPUT_IS_LIST = (True, True, True, True, True, True)
    FUNCTION = "render_all_maps"
    CATEGORY = "MIDI-3D"

    def render_all_maps(self, glb_path, render_resolution, lineart_threshold, camera_azimuth, camera_elevation):
        import torch
        import torch.nn.functional as F
        import os
        import trimesh
        from mvadapter.utils.mesh_utils import NVDiffRastContextWrapper, render, get_orthogonal_camera, load_mesh
        from comfy.model_management import soft_empty_cache
        import gc

        # 硬编码最优参数
        FIXED_DISTANCE = 2.2
        FIXED_BOUNDS = 0.6

        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # --- Sobel Helper ---
        def get_edge_map(img_tensor, threshold=1.0):
            if img_tensor.dim() == 3: img_tensor = img_tensor.unsqueeze(-1)
            x = img_tensor.permute(0, 3, 1, 2)
            b, c, h, w = x.shape
            k_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=torch.float32).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
            k_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device, dtype=torch.float32).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
            edge_x = F.conv2d(x, k_x, padding=1, groups=c)
            edge_y = F.conv2d(x, k_y, padding=1, groups=c)
            magnitude = torch.sqrt(edge_x**2 + edge_y**2)
            if c > 1: magnitude = magnitude.mean(dim=1, keepdim=True)
            edge_map = (magnitude * threshold * 5.0).clamp(0, 1)
            return edge_map.permute(0, 2, 3, 1)
        # --------------------

        # 1. Load & Init
        scene = trimesh.load(glb_path, force="scene", process=False)
        meshes = list(scene.geometry.values())
        
        try:
            ctx = NVDiffRastContextWrapper(device=device, context_type='cuda')
        except Exception as e:
            print(f"[Renderer] Init Failed: {e}")
            return ([], [], [], [], [], [])

        # 刚体相机参数计算
        final_azimuths, final_elevations = calculate_six_views(camera_azimuth, camera_elevation)

        cameras = get_orthogonal_camera(
            elevation_deg=final_elevations,
            distance=[FIXED_DISTANCE] * 6,
            left=-FIXED_BOUNDS, right=FIXED_BOUNDS, bottom=-FIXED_BOUNDS, top=FIXED_BOUNDS,
            azimuth_deg=final_azimuths,
            device=device,
        )

        rgb_grids, depth_grids, normal_grids, pos_grids, lineart_grids, mask_grids = [], [], [], [], [], []
        
        tmp_dir = os.path.join(folder_paths.get_temp_directory(), "midi_3d_render_full")
        os.makedirs(tmp_dir, exist_ok=True)

        print(f"[MIDI-3D] Rendering (Az: {camera_azimuth}, El: {camera_elevation})...")

        for i, mesh_obj in enumerate(meshes):
            mesh_path = os.path.join(tmp_dir, f"render_mesh_{i}.glb")
            mesh_obj.export(mesh_path)
            
            try:
                mesh = load_mesh(mesh_path, rescale=True, move_to_center=True, device=device)
            except Exception as e:
                print(f"[Warning] Failed to load mesh {i}: {e}")
                continue
            
            has_uv = hasattr(mesh, 'v_tex') and mesh.v_tex is not None
            
            render_out = render(ctx, mesh, cameras, height=render_resolution, width=render_resolution, 
                                render_attr=has_uv, render_depth=True, render_normal=True, attr_background=0.0) 
            
            if has_uv and render_out.attr is not None:
                albedo = render_out.attr 
            else:
                b, h, w = render_out.pos.shape[:3]
                albedo = torch.ones((b, h, w, 3), device=device) * 0.7 
            
            geom_normal = render_out.normal
            if geom_normal.dim() == 3: geom_normal = geom_normal.unsqueeze(-1)
            shading = 0.5 + 0.5 * geom_normal[..., 2:3].abs()
            lit_rgb = (albedo * shading).clamp(0, 1)

            depth_vis = render_out.depth.clamp(0, 1)
            
            edge_depth = get_edge_map(depth_vis, threshold=lineart_threshold)
            edge_normal = get_edge_map(geom_normal, threshold=lineart_threshold)
            lineart_vis = torch.max(edge_depth, edge_normal)

            mask_vis = render_out.mask.float() 

            if depth_vis.dim() == 3: depth_vis = depth_vis.unsqueeze(-1)
            if depth_vis.shape[-1] == 1: depth_vis = depth_vis.expand(-1, -1, -1, 3)
            if lineart_vis.shape[-1] == 1: lineart_vis = lineart_vis.expand(-1, -1, -1, 3)
            if mask_vis.dim() == 3: mask_vis = mask_vis.unsqueeze(-1)
            
            # MASK Output [B, H, W]
            mask_out = mask_vis.squeeze(-1) if mask_vis.shape[-1] == 1 else mask_vis

            normal_vis = (geom_normal / 2 + 0.5).clamp(0, 1)
            pos_vis = (render_out.pos + 0.5).clamp(0, 1)
            
            def make_grid_tensor(batch):
                grid = torch.cat([img for img in batch], dim=1).unsqueeze(0)
                return grid.cpu()
            
            def make_mask_grid(batch):
                grid = torch.cat([m for m in batch], dim=1).unsqueeze(0)
                return grid.cpu()

            rgb_grids.append(make_grid_tensor(lit_rgb))
            depth_grids.append(make_grid_tensor(depth_vis))
            normal_grids.append(make_grid_tensor(normal_vis))
            pos_grids.append(make_grid_tensor(pos_vis))
            lineart_grids.append(make_grid_tensor(lineart_vis))
            mask_grids.append(make_mask_grid(mask_out))
            
            del mesh, render_out, albedo, geom_normal, shading, lit_rgb, depth_vis, lineart_vis, mask_vis
            torch.cuda.empty_cache()

        del ctx, cameras
        soft_empty_cache()
        gc.collect()
        
        return (rgb_grids, depth_grids, normal_grids, pos_grids, lineart_grids, mask_grids)

# ==============================================================================
# Node Registration
# ==============================================================================
NODE_CLASS_MAPPINGS = {
    "MIDI3DLoader": MIDI3DLoader,
    "MIDI3DSampler": MIDI3DSampler,
    "MIDI3DInstanceCropper": MIDI3DInstanceCropper,
    "MIDI3DTextureBaker": MIDI3DTextureBaker,
    "MIDI3DAllPassRenderer": MIDI3DAllPassRenderer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MIDI3DLoader": "MIDI-3D Model Loader",
    "MIDI3DSampler": "MIDI-3D Geometry Sampler",
    "MIDI3DInstanceCropper": "MIDI-3D Instance Cropper",
    "MIDI3DTextureBaker": "MIDI-3D Texture Baker",
    "MIDI3DAllPassRenderer": "MIDI-3D Renderer",
}