import torch
import numpy as np
import os
import sys

from torchvision import transforms
from PIL import Image

# Add the project root to the path to import modules
sys.path.append('/workspace')

from network.softconvmask import SoftConvNotLearnedMaskUNet
from lib.image import unnormalize
from lib.img_io import writeEXR
from lib.util import get_saturated_regions
from lib.io import load_ckpt
import opt

class HDRReconstructionNode:
    """
    ComfyUI node for HDR reconstruction from a single LDR image using a trained CNN model.
    """
    def __init__(self):
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": "/workspace/checkpoints/model.pth"}),
                "output_format": (["EXR", "PNG"], {"default": "EXR"}),
            },
        }
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("hdr_output", "gamma_output", "mask_output", "output_path")
    FUNCTION = "reconstruct_hdr"
    CATEGORY = "Image/HDR"

    def reconstruct_hdr(self, image, model_path, output_format):
        # Load the model if not already loaded
        if self.model is None:
            self.model = SoftConvNotLearnedMaskUNet().to(self.device)
            load_ckpt(model_path, [('model', self.model)])
            self.model.eval()
        
        # Convert ComfyUI image format (B, H, W, C) to (B, C, H, W)
        image = image.permute(0, 3, 1, 2)
        
        # Process each image in the batch
        hdr_outputs = []
        gamma_outputs = []
        mask_outputs = []
        
        for img_tensor in image:
            # Normalize the image
            img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
            img_normalized = transforms.Normalize(mean=opt.MEAN, std=opt.STD)(img_tensor)
            
            # Get saturation mask
            img_np = img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()  # Convert to HWC format
            conv_mask = 1 - get_saturated_regions(img_np)
            conv_mask = torch.from_numpy(conv_mask).permute(2, 0, 1).unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                pred_img = self.model(img_normalized.to(self.device), conv_mask)
            
            # Convert back to image format
            img_unnormalized = unnormalize(img_normalized).squeeze(0).permute(1, 2, 0).cpu().numpy()
            mask_np = conv_mask.squeeze(0).permute(1, 2, 0).cpu().numpy()
            pred_img_np = pred_img.cpu().squeeze(0).permute(1, 2, 0).numpy()
            
            # Apply HDR reconstruction formula
            y_predict = np.exp(pred_img_np) - 1
            gamma = np.power(img_unnormalized, 2)
            
            # Combine results
            H = mask_np * gamma + (1 - mask_np) * y_predict
            
            # Convert to tensor format for ComfyUI
            H_tensor = torch.from_numpy(H).unsqueeze(0)
            gamma_tensor = torch.from_numpy(gamma).unsqueeze(0)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
            
            hdr_outputs.append(H_tensor)
            gamma_outputs.append(gamma_tensor)
            mask_outputs.append(mask_tensor)
        
        # Stack the outputs
        hdr_batch = torch.cat(hdr_outputs, dim=0)
        gamma_batch = torch.cat(gamma_outputs, dim=0)
        mask_batch = torch.cat(mask_outputs, dim=0)
        
        # Create output path
        output_path = f"/workspace/output/hdr_result.{output_format.lower()}"
        
        # Save the HDR result as EXR
        os.makedirs("/workspace/output", exist_ok=True)
        writeEXR(hdr_batch[0].numpy(), output_path)
        
        return (hdr_batch, gamma_batch, mask_batch, output_path)

class LoadHDRModel:
    """
    ComfyUI node to load the HDR reconstruction model.
    """
    def __init__(self):
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": ("STRING", {"default": "/workspace/checkpoints/model.pth"}),
            },
        }
    
    RETURN_TYPES = ("HDR_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "Loaders"

    def load_model(self, model_path):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = SoftConvNotLearnedMaskUNet().to(device)
        load_ckpt(model_path, [('model', model)])
        model.eval()
        return (model,)

class HDRReconstructionAdvancedNode:
    """
    Advanced HDR reconstruction node that accepts a pre-loaded model.
    """
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("HDR_MODEL",),
                "output_format": (["EXR", "PNG"], {"default": "EXR"}),
            },
        }
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("hdr_output", "gamma_output", "mask_output", "output_path")
    FUNCTION = "reconstruct_hdr"
    CATEGORY = "Image/HDR"

    def reconstruct_hdr(self, image, model, output_format):
        # Convert ComfyUI image format (B, H, W, C) to (B, C, H, W)
        image = image.permute(0, 3, 1, 2)
        
        # Process each image in the batch
        hdr_outputs = []
        gamma_outputs = []
        mask_outputs = []
        
        for img_tensor in image:
            # Normalize the image
            img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
            img_normalized = transforms.Normalize(mean=opt.MEAN, std=opt.STD)(img_tensor)
            
            # Get saturation mask
            img_np = img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()  # Convert to HWC format
            conv_mask = 1 - get_saturated_regions(img_np)
            conv_mask = torch.from_numpy(conv_mask).permute(2, 0, 1).unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                pred_img = model(img_normalized.to(self.device), conv_mask)
            
            # Convert back to image format
            img_unnormalized = unnormalize(img_normalized).squeeze(0).permute(1, 2, 0).cpu().numpy()
            mask_np = conv_mask.squeeze(0).permute(1, 2, 0).cpu().numpy()
            pred_img_np = pred_img.cpu().squeeze(0).permute(1, 2, 0).numpy()
            
            # Apply HDR reconstruction formula
            y_predict = np.exp(pred_img_np) - 1
            gamma = np.power(img_unnormalized, 2)
            
            # Combine results
            H = mask_np * gamma + (1 - mask_np) * y_predict
            
            # Convert to tensor format for ComfyUI
            H_tensor = torch.from_numpy(H).unsqueeze(0)
            gamma_tensor = torch.from_numpy(gamma).unsqueeze(0)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)
            
            hdr_outputs.append(H_tensor)
            gamma_outputs.append(gamma_tensor)
            mask_outputs.append(mask_tensor)
        
        # Stack the outputs
        hdr_batch = torch.cat(hdr_outputs, dim=0)
        gamma_batch = torch.cat(gamma_outputs, dim=0)
        mask_batch = torch.cat(mask_outputs, dim=0)
        
        # Create output path
        output_path = f"/workspace/output/hdr_result.{output_format.lower()}"
        
        # Save the HDR result as EXR
        os.makedirs("/workspace/output", exist_ok=True)
        writeEXR(hdr_batch[0].numpy(), output_path)
        
        return (hdr_batch, gamma_batch, mask_batch, output_path)

# Node mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "HDRReconstructionNode": HDRReconstructionNode,
    "LoadHDRModel": LoadHDRModel,
    "HDRReconstructionAdvancedNode": HDRReconstructionAdvancedNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HDRReconstructionNode": "HDR Reconstruction",
    "LoadHDRModel": "Load HDR Model",
    "HDRReconstructionAdvancedNode": "HDR Reconstruction (Advanced)",
}