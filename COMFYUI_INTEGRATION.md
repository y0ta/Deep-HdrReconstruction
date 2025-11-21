# ComfyUI Integration for Deep HDR Reconstruction

This repository has been integrated with ComfyUI to provide HDR reconstruction capabilities through custom nodes. Below are the details of the custom nodes and workflow created.

## Custom Nodes

### 1. HDRReconstructionNode
- **Category**: Image/HDR
- **Function**: Performs HDR reconstruction from a single LDR image using the trained CNN model
- **Inputs**:
  - `image`: Input LDR image (IMAGE type)
  - `model_path`: Path to the trained model checkpoint (STRING)
  - `output_format`: Output format (EXR or PNG)
- **Outputs**:
  - `hdr_output`: Reconstructed HDR image (IMAGE type)
  - `gamma_output`: Gamma-corrected image (IMAGE type)
  - `mask_output`: Saturation mask (IMAGE type)
  - `output_path`: Path to saved EXR file (STRING)

### 2. LoadHDRModel
- **Category**: Loaders
- **Function**: Loads the HDR reconstruction model for reuse
- **Inputs**:
  - `model_path`: Path to the trained model checkpoint (STRING)
- **Outputs**:
  - `model`: Loaded HDR model (HDR_MODEL type)

### 3. HDRReconstructionAdvancedNode
- **Category**: Image/HDR
- **Function**: Advanced HDR reconstruction node that accepts a pre-loaded model
- **Inputs**:
  - `image`: Input LDR image (IMAGE type)
  - `model`: Pre-loaded HDR model (HDR_MODEL type)
  - `output_format`: Output format (EXR or PNG)
- **Outputs**:
  - `hdr_output`: Reconstructed HDR image (IMAGE type)
  - `gamma_output`: Gamma-corrected image (IMAGE type)
  - `mask_output`: Saturation mask (IMAGE type)
  - `output_path`: Path to saved EXR file (STRING)

## Installation

To use these custom nodes in ComfyUI:

1. Copy the `comfyui_nodes` directory to your ComfyUI installation's `custom_nodes` directory:
   ```
   cp -r /workspace/comfyui_nodes /path/to/ComfyUI/custom_nodes/
   ```

2. Restart ComfyUI to load the new nodes.

## Usage

### Basic Workflow
1. Load an image using the standard `LoadImage` node
2. Connect the image to the `HDRReconstructionNode`
3. Provide the path to the trained model checkpoint
4. Connect the HDR output to a `SaveImage` node to save the result

### Advanced Workflow
1. Load the model once using the `LoadHDRModel` node
2. Use the `HDRReconstructionAdvancedNode` with the pre-loaded model for multiple images
3. This is more efficient when processing multiple images

## Model Requirements

The HDR reconstruction model requires a trained checkpoint file. You can download the pretrained model from the original repository:

[Google Drive Link](https://drive.google.com/file/d/14pvaYHS1_tlu_xhhr9xrUNcXHIZVSdII/view?usp=sharing)

Place the model file at `/workspace/checkpoints/model.pth` or update the path in the node parameters.

## Workflow File

The `comfyui_workflow.json` file contains a sample workflow that demonstrates how to use the HDR reconstruction nodes. You can import this workflow directly into ComfyUI.

## Technical Details

The HDR reconstruction follows the methodology described in the paper "Single Image HDR Reconstruction Using a CNN with Masked Features and Perceptual Loss" (SIGGRAPH 2020). The process includes:

1. Detection of saturated regions in the input image
2. Application of the trained CNN model to reconstruct HDR values
3. Combination of the reconstructed and original image regions
4. Output of the final HDR image in EXR format