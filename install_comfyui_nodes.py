#!/usr/bin/env python
"""
Installation script for ComfyUI HDR Reconstruction nodes
"""
import os
import shutil
import sys
from pathlib import Path

def install_nodes(comfyui_path=None):
    """
    Install the custom nodes to ComfyUI
    """
    # Find ComfyUI path if not provided
    if comfyui_path is None:
        # Look for common ComfyUI locations
        possible_paths = [
            "./ComfyUI",
            "../ComfyUI", 
            os.path.expanduser("~/ComfyUI"),
            os.path.expanduser("~/Desktop/ComfyUI"),
        ]
        
        for path in possible_paths:
            if os.path.exists(path) and os.path.isdir(path):
                comfyui_path = path
                break
    
    if comfyui_path is None:
        print("Error: Could not find ComfyUI installation.")
        print("Please specify the path to your ComfyUI installation.")
        return False
    
    comfyui_path = Path(comfyui_path)
    custom_nodes_path = comfyui_path / "custom_nodes"
    
    if not custom_nodes_path.exists():
        print(f"Error: {custom_nodes_path} does not exist.")
        return False
    
    # Source and destination paths
    src_nodes_path = Path(__file__).parent / "comfyui_nodes"
    dst_nodes_path = custom_nodes_path / "comfyui-hdr-reconstruction"
    
    # Copy the nodes
    if dst_nodes_path.exists():
        print(f"Removing existing installation at {dst_nodes_path}")
        shutil.rmtree(dst_nodes_path)
    
    print(f"Installing nodes from {src_nodes_path} to {dst_nodes_path}")
    shutil.copytree(src_nodes_path, dst_nodes_path)
    
    print("Installation completed successfully!")
    print(f"Nodes installed to: {dst_nodes_path}")
    print("Please restart ComfyUI to load the new nodes.")
    
    return True

if __name__ == "__main__":
    comfyui_path = None
    if len(sys.argv) > 1:
        comfyui_path = sys.argv[1]
    
    install_nodes(comfyui_path)