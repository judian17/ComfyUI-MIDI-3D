from typing import Optional
import torch
import torch.nn.functional as F
import numpy as np
import cv2

# ---------------------------------------------------------------------
# 辅助函数：PyTorch 实现形态学操作 (依然在 GPU 上跑，速度快)
# ---------------------------------------------------------------------
def _morphology_torch(mask: torch.Tensor, kernel_size: int, op: str):
    """
    使用 MaxPool2d 模拟膨胀(Dilate)和腐蚀(Erode)
    mask: (B, H, W) or (H, W)
    """
    is_batch = mask.dim() == 3
    if not is_batch:
        mask = mask.unsqueeze(0)
    
    # 增加通道维度 (B, 1, H, W)
    mask = mask.unsqueeze(1).float()
    
    # Padding 大小，保持尺寸不变
    pad = kernel_size // 2
    
    if op == 'dilate':
        # 膨胀 = MaxPool
        out = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    elif op == 'erode':
        # 腐蚀 = -MaxPool(-x)
        out = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    else:
        raise ValueError(f"Unknown op: {op}")
    
    # 恢复维度
    out = out.squeeze(1)
    if not is_batch:
        out = out.squeeze(0)
        
    return out

# ---------------------------------------------------------------------
# 替换后的接口函数 (保持函数签名与原版一致)
# ---------------------------------------------------------------------

def inpaint_cvc(
    image: torch.Tensor,
    mask: torch.Tensor,
    padding_size: int,
    return_dtype: Optional[torch.dtype] = None,
):
    """
    使用 OpenCV CPU 进行 Inpaint 替代 CVCUDA
    image: (H, W, C)
    mask: (H, W)
    """
    input_dtype = image.dtype
    input_device = image.device

    # 1. 转到 CPU numpy
    # 确保是 0-255 uint8
    img_np = (image.detach().cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
    mask_np = (mask.detach().cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
    
    # 2. 使用 OpenCV 修复
    # cv2.INPAINT_TELEA 是最常用的快速算法
    # padding_size 在这里作为修复半径
    radius = max(3, padding_size)
    out_np = cv2.inpaint(img_np, mask_np, radius, cv2.INPAINT_TELEA)
    
    # 3. 转回 PyTorch GPU
    output = torch.from_numpy(out_np).to(device=input_device)
    
    if return_dtype == torch.uint8 or input_dtype == torch.uint8:
        return output
    
    return output.to(dtype=input_dtype) / 255.0


def batch_inpaint_cvc(
    images: torch.Tensor,
    masks: torch.Tensor,
    padding_size: int,
    return_dtype: Optional[torch.dtype] = None,
):
    # 简单的循环处理，因为 cv2.inpaint 不支持 Batch
    output = torch.stack(
        [
            inpaint_cvc(image, mask, padding_size, return_dtype)
            for (image, mask) in zip(images, masks)
        ],
        axis=0,
    )
    return output


def batch_erode(
    masks: torch.Tensor, kernel_size: int, return_dtype: Optional[torch.dtype] = None
):
    """
    使用 PyTorch MaxPool 实现腐蚀
    """
    input_dtype = masks.dtype
    
    # 确保是 0/1 或 0/255
    masks_float = masks.float()
    if masks_float.max() > 1.1:
        masks_float = masks_float / 255.0
        
    # 执行腐蚀
    out = _morphology_torch(masks_float, kernel_size, 'erode')
    
    # 恢复类型
    if return_dtype == torch.uint8 or input_dtype == torch.uint8:
        return (out * 255).to(torch.uint8)
    
    # 保持 bool 或 float
    if input_dtype == torch.bool:
        return out > 0.5
        
    return out.to(input_dtype)


def batch_dilate(
    masks: torch.Tensor, kernel_size: int, return_dtype: Optional[torch.dtype] = None
):
    """
    使用 PyTorch MaxPool 实现膨胀
    """
    input_dtype = masks.dtype
    
    masks_float = masks.float()
    if masks_float.max() > 1.1:
        masks_float = masks_float / 255.0
        
    # 执行膨胀
    out = _morphology_torch(masks_float, kernel_size, 'dilate')
    
    if return_dtype == torch.uint8 or input_dtype == torch.uint8:
        return (out * 255).to(torch.uint8)

    if input_dtype == torch.bool:
        return out > 0.5
        
    return out.to(input_dtype)