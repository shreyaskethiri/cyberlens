---
library_name: pytorch
license: apache-2.0
tags:
- real_time
- android
pipeline_tag: image-to-image

---

![](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/basicvsr_pp/web-assets/model_demo.png)

# BasicVSR-PlusPlus: Optimized for Qualcomm Devices

BasicVSR++ is a video super-resolution model that upscales low-resolution video frames by 4x using bidirectional temporal propagation, second-order deformable alignment, and SPyNet optical flow estimation (CVPR 2022).

This is based on the implementation of BasicVSR-PlusPlus found [here](https://github.com/ckkelvinchan/BasicVSR_PlusPlus).
This repository contains pre-exported model files optimized for Qualcomm® devices. You can use the [Qualcomm® AI Hub Models](https://github.com/qualcomm/ai-hub-models/blob/v0.68.0/src/qai_hub_models/models/basicvsr_pp) library to export with custom configurations. More details on model performance across various devices, can be found [here](#performance-summary).

Qualcomm AI Hub Models uses [Qualcomm AI Hub Workbench](https://workbench.aihub.qualcomm.com) to compile, profile, and evaluate this model. [Sign up](https://myaccount.qualcomm.com/signup) to run these models on a hosted Qualcomm® device.

## Getting Started
There are two ways to deploy this model on your device:

### Option 1: Download Pre-Exported Models

Below are pre-exported model assets ready for deployment.

| Runtime | Precision | Chipset | SDK Versions | Download |
|---|---|---|---|---|
| ONNX | float | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/basicvsr_pp/releases/v0.68.0/basicvsr_pp-onnx-float.zip)
| ONNX | w8a8 | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/basicvsr_pp/releases/v0.68.0/basicvsr_pp-onnx-w8a8.zip)
| QNN_DLC | float | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/basicvsr_pp/releases/v0.68.0/basicvsr_pp-qnn_dlc-float.zip)
| QNN_DLC | w8a8 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/basicvsr_pp/releases/v0.68.0/basicvsr_pp-qnn_dlc-w8a8.zip)

For more device-specific assets and performance metrics, visit **[BasicVSR-PlusPlus on Qualcomm® AI Hub](https://aihub.qualcomm.com/models/basicvsr_pp)**.


### Option 2: Export with Custom Configurations

Use the [Qualcomm® AI Hub Models](https://github.com/qualcomm/ai-hub-models/blob/v0.68.0/src/qai_hub_models/models/basicvsr_pp) Python library to compile and export the model with your own:
- Custom weights (e.g., fine-tuned checkpoints)
- Custom input shapes
- Target device and runtime configurations

This option is ideal if you need to customize the model beyond the default configuration provided here.

See our repository for [BasicVSR-PlusPlus on GitHub](https://github.com/qualcomm/ai-hub-models/blob/v0.68.0/src/qai_hub_models/models/basicvsr_pp) for usage instructions.

## Model Details

**Model Type:** Model_use_case.super_resolution

**Model Stats:**
- Input resolution: 64x64
- Model checkpoint: basicvsr_plusplus_reds4.pth
- Model size (feat_extract) (float): 1.42 MB
- Model size (feat_extract) (w8a8): 441 KB
- Model size (flownet) (float): 5.85 MB
- Model size (flownet) (w8a8): 1.66 MB
- Model size (prop_backward_1) (float): 6.68 MB
- Model size (prop_backward_1) (w8a8): 2.89 MB
- Model size (prop_backward_2) (float): 6.96 MB
- Model size (prop_backward_2) (w8a8): 2.96 MB
- Model size (prop_forward_1) (float): 6.82 MB
- Model size (prop_forward_1) (w8a8): 2.93 MB
- Model size (prop_forward_2) (float): 7.11 MB
- Model size (prop_forward_2) (w8a8): 3.00 MB
- Model size (reconstruction) (float): 3.40 MB
- Model size (reconstruction) (w8a8): 991 KB
- Number of input frames: 2
- Number of parameters (feat_extract): 371K
- Number of parameters (flownet): 1.52M
- Number of parameters (prop_backward_1): 1.71M
- Number of parameters (prop_backward_2): 1.78M
- Number of parameters (prop_forward_1): 1.74M
- Number of parameters (prop_forward_2): 1.82M
- Number of parameters (reconstruction): 888K

## Performance Summary
| Model | Runtime | Precision | Chipset | Inference Time (ms) | Peak Memory Range (MB) | Primary Compute Unit
|---|---|---|---|---|---|---
| feat_extract | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.241 ms | 0 - 26 MB | NPU
| feat_extract | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 0.268 ms | 0 - 24 MB | NPU
| feat_extract | ONNX | float | Snapdragon® X2 Elite | 0.255 ms | 3 - 3 MB | NPU
| feat_extract | ONNX | float | Snapdragon® X Elite | 0.415 ms | 2 - 2 MB | NPU
| feat_extract | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 0.688 ms | 1 - 45 MB | NPU
| feat_extract | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 0.871 ms | 0 - 4 MB | NPU
| feat_extract | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.434 ms | 0 - 2 MB | NPU
| feat_extract | ONNX | float | Qualcomm® QCS8450 | 0.688 ms | 1 - 45 MB | NPU
| feat_extract | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 0.761 ms | 0 - 4 MB | NPU
| feat_extract | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 0.415 ms | 2 - 2 MB | NPU
| feat_extract | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 0.268 ms | 0 - 24 MB | NPU
| feat_extract | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.212 ms | 0 - 24 MB | NPU
| feat_extract | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 0.212 ms | 0 - 24 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.109 ms | 0 - 26 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 0.128 ms | 0 - 25 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® X2 Elite | 0.102 ms | 1 - 1 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® X Elite | 0.166 ms | 1 - 1 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 0.281 ms | 1 - 41 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 0.858 ms | 0 - 3 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 0.361 ms | 0 - 4 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.186 ms | 0 - 2 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® QCS8450 | 0.281 ms | 1 - 41 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 0.218 ms | 0 - 4 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 0.166 ms | 1 - 1 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 1.92 ms | 0 - 26 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 0.234 ms | 0 - 25 MB | NPU
| feat_extract | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 0.128 ms | 0 - 25 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 0.234 ms | 0 - 25 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.094 ms | 0 - 26 MB | NPU
| feat_extract | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 0.09 ms | 0 - 26 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.232 ms | 0 - 24 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 0.272 ms | 0 - 23 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® X2 Elite | 0.346 ms | 0 - 0 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® X Elite | 0.528 ms | 0 - 0 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 0.68 ms | 0 - 41 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 0.801 ms | 0 - 4 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.427 ms | 0 - 1 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® QCS8450 | 0.68 ms | 0 - 41 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 0.718 ms | 2 - 5 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 0.528 ms | 0 - 0 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 0.272 ms | 0 - 23 MB | NPU
| feat_extract | QNN_DLC | float | Qualcomm® SA8295P | 0.886 ms | 0 - 22 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.229 ms | 0 - 25 MB | NPU
| feat_extract | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 0.227 ms | 0 - 25 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.104 ms | 0 - 23 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 0.116 ms | 0 - 24 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 0.2 ms | 0 - 0 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® X Elite | 0.267 ms | 0 - 0 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 0.264 ms | 0 - 39 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 0.187 ms | 0 - 3 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.176 ms | 0 - 1 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 0.264 ms | 0 - 39 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 0.184 ms | 0 - 3 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 0.267 ms | 0 - 0 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 0.116 ms | 0 - 24 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Qualcomm® SA8295P | 0.415 ms | 0 - 22 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.103 ms | 0 - 25 MB | NPU
| feat_extract | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 0.108 ms | 0 - 25 MB | NPU
| flownet | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.393 ms | 0 - 30 MB | NPU
| flownet | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 0.464 ms | 0 - 29 MB | NPU
| flownet | ONNX | float | Snapdragon® X2 Elite | 0.425 ms | 1 - 1 MB | NPU
| flownet | ONNX | float | Snapdragon® X Elite | 0.774 ms | 0 - 0 MB | NPU
| flownet | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 1.113 ms | 0 - 49 MB | NPU
| flownet | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 1.188 ms | 0 - 4 MB | NPU
| flownet | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.753 ms | 0 - 5 MB | NPU
| flownet | ONNX | float | Qualcomm® QCS8450 | 1.113 ms | 0 - 49 MB | NPU
| flownet | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 1.08 ms | 0 - 4 MB | NPU
| flownet | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 0.774 ms | 0 - 0 MB | NPU
| flownet | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 0.464 ms | 0 - 29 MB | NPU
| flownet | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.351 ms | 0 - 29 MB | NPU
| flownet | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 0.374 ms | 0 - 29 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.237 ms | 0 - 33 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 0.255 ms | 0 - 34 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® X2 Elite | 0.238 ms | 1 - 1 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® X Elite | 0.39 ms | 0 - 0 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 0.467 ms | 0 - 55 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 1.117 ms | 0 - 3 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 0.495 ms | 0 - 4 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.401 ms | 0 - 3 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® QCS8450 | 0.467 ms | 0 - 55 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 0.42 ms | 0 - 4 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 0.39 ms | 0 - 0 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 2.456 ms | 0 - 38 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 0.451 ms | 0 - 34 MB | NPU
| flownet | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 0.255 ms | 0 - 34 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 0.451 ms | 0 - 34 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.205 ms | 0 - 34 MB | NPU
| flownet | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 0.229 ms | 0 - 34 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.384 ms | 0 - 28 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 0.45 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® X2 Elite | 0.534 ms | 0 - 0 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® X Elite | 0.863 ms | 0 - 0 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 1.094 ms | 0 - 45 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 1.142 ms | 0 - 3 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.723 ms | 0 - 1 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® QCS8450 | 1.094 ms | 0 - 45 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 1.064 ms | 0 - 2 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 0.863 ms | 0 - 0 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 0.45 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | float | Qualcomm® SA8295P | 1.367 ms | 0 - 25 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.346 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 0.359 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.235 ms | 0 - 28 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 0.252 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 0.339 ms | 0 - 0 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® X Elite | 0.497 ms | 0 - 0 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 0.472 ms | 0 - 44 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 0.404 ms | 0 - 3 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.395 ms | 0 - 2 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 0.472 ms | 0 - 44 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 0.418 ms | 0 - 2 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 0.497 ms | 0 - 0 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 0.252 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | w8a8 | Qualcomm® SA8295P | 0.693 ms | 0 - 27 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.203 ms | 0 - 28 MB | NPU
| flownet | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 0.223 ms | 0 - 28 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.71 ms | 3 - 415 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 18.886 ms | 5 - 409 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® X2 Elite | 15.104 ms | 3 - 3 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® X Elite | 37.706 ms | 4 - 4 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 52.041 ms | 5 - 471 MB | NPU
| prop_backward_1 | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 33.918 ms | 5 - 9 MB | NPU
| prop_backward_1 | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.509 ms | 2 - 8 MB | NPU
| prop_backward_1 | ONNX | float | Qualcomm® QCS8450 | 52.041 ms | 5 - 471 MB | NPU
| prop_backward_1 | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 42.68 ms | 3 - 7 MB | NPU
| prop_backward_1 | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 37.706 ms | 4 - 4 MB | NPU
| prop_backward_1 | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 18.886 ms | 5 - 409 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 14.796 ms | 5 - 420 MB | NPU
| prop_backward_1 | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.085 ms | 5 - 426 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.533 ms | 1 - 424 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 18.843 ms | 0 - 407 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® X2 Elite | 15.332 ms | 1 - 1 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® X Elite | 37.557 ms | 1 - 1 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 51.286 ms | 1 - 478 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 492.315 ms | 180 - 185 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 32.642 ms | 1 - 6 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.543 ms | 0 - 9 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® QCS8450 | 51.286 ms | 1 - 478 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 37.657 ms | 1 - 5 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 37.557 ms | 1 - 1 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 745.515 ms | 108 - 465 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 250.975 ms | 170 - 524 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 18.843 ms | 0 - 407 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 250.975 ms | 170 - 524 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 12.172 ms | 1 - 398 MB | NPU
| prop_backward_1 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 20.102 ms | 1 - 390 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 15.878 ms | 0 - 402 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 19.34 ms | 0 - 398 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® X2 Elite | 16.835 ms | 0 - 0 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® X Elite | 40.892 ms | 0 - 0 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 53.153 ms | 0 - 458 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 34.642 ms | 0 - 4 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 39.298 ms | 0 - 3 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® QCS8450 | 53.153 ms | 0 - 458 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 42.678 ms | 2 - 5 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 40.892 ms | 0 - 0 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 19.34 ms | 0 - 398 MB | NPU
| prop_backward_1 | QNN_DLC | float | Qualcomm® SA8295P | 51.475 ms | 0 - 420 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 14.485 ms | 0 - 403 MB | NPU
| prop_backward_1 | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.054 ms | 0 - 414 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 15.055 ms | 1 - 401 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 20.065 ms | 0 - 387 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 15.63 ms | 1 - 1 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® X Elite | 38.034 ms | 1 - 1 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 51.246 ms | 1 - 455 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 31.932 ms | 1 - 5 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.597 ms | 1 - 173 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 51.246 ms | 1 - 455 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 38.306 ms | 2 - 6 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 38.034 ms | 1 - 1 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 20.065 ms | 0 - 387 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Qualcomm® SA8295P | 44.444 ms | 1 - 399 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 12.016 ms | 1 - 406 MB | NPU
| prop_backward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 17.935 ms | 1 - 374 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 17.65 ms | 5 - 438 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 19.028 ms | 7 - 425 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® X2 Elite | 15.429 ms | 8 - 8 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® X Elite | 38.177 ms | 8 - 8 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 54.456 ms | 7 - 475 MB | NPU
| prop_backward_2 | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 34.606 ms | 5 - 9 MB | NPU
| prop_backward_2 | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.949 ms | 5 - 9 MB | NPU
| prop_backward_2 | ONNX | float | Qualcomm® QCS8450 | 54.456 ms | 7 - 475 MB | NPU
| prop_backward_2 | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 43.904 ms | 5 - 9 MB | NPU
| prop_backward_2 | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 38.177 ms | 8 - 8 MB | NPU
| prop_backward_2 | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 19.028 ms | 7 - 425 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 14.172 ms | 7 - 427 MB | NPU
| prop_backward_2 | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.575 ms | 5 - 435 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.736 ms | 1 - 425 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 19.026 ms | 1 - 407 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® X2 Elite | 15.445 ms | 1 - 1 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® X Elite | 37.26 ms | 1 - 1 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 50.889 ms | 1 - 478 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 463.729 ms | 181 - 186 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 32.757 ms | 1 - 7 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.133 ms | 0 - 8 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® QCS8450 | 50.889 ms | 1 - 478 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 38.848 ms | 1 - 6 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 37.26 ms | 1 - 1 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 764.027 ms | 110 - 468 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 250.914 ms | 129 - 483 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 19.026 ms | 1 - 407 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 250.914 ms | 129 - 483 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 12.258 ms | 1 - 383 MB | NPU
| prop_backward_2 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 19.596 ms | 1 - 407 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 15.87 ms | 0 - 414 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 19.451 ms | 0 - 406 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® X2 Elite | 16.75 ms | 0 - 0 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® X Elite | 41.882 ms | 0 - 0 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 53.868 ms | 0 - 459 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 34.887 ms | 0 - 4 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 40.247 ms | 0 - 3 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® QCS8450 | 53.868 ms | 0 - 459 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 43.324 ms | 2 - 5 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 41.882 ms | 0 - 0 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 19.451 ms | 0 - 406 MB | NPU
| prop_backward_2 | QNN_DLC | float | Qualcomm® SA8295P | 50.99 ms | 0 - 419 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 15.401 ms | 0 - 412 MB | NPU
| prop_backward_2 | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.268 ms | 0 - 424 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.923 ms | 1 - 401 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 17.774 ms | 1 - 389 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 14.854 ms | 1 - 1 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® X Elite | 38.029 ms | 1 - 1 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 51.199 ms | 1 - 449 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 31.745 ms | 1 - 6 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.688 ms | 1 - 5 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 51.199 ms | 1 - 449 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 38.791 ms | 3 - 7 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 38.029 ms | 1 - 1 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 17.774 ms | 1 - 389 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Qualcomm® SA8295P | 44.112 ms | 1 - 400 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 12.489 ms | 1 - 363 MB | NPU
| prop_backward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 17.934 ms | 1 - 373 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.971 ms | 4 - 416 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 18.912 ms | 6 - 415 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® X2 Elite | 14.916 ms | 4 - 4 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® X Elite | 37.487 ms | 4 - 4 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 52.377 ms | 5 - 471 MB | NPU
| prop_forward_1 | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 33.829 ms | 5 - 9 MB | NPU
| prop_forward_1 | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.271 ms | 4 - 9 MB | NPU
| prop_forward_1 | ONNX | float | Qualcomm® QCS8450 | 52.377 ms | 5 - 471 MB | NPU
| prop_forward_1 | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 43.554 ms | 5 - 9 MB | NPU
| prop_forward_1 | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 37.487 ms | 4 - 4 MB | NPU
| prop_forward_1 | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 18.912 ms | 6 - 415 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 14.509 ms | 6 - 417 MB | NPU
| prop_forward_1 | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.209 ms | 6 - 427 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 15.609 ms | 1 - 429 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 18.859 ms | 0 - 407 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® X2 Elite | 15.268 ms | 1 - 1 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® X Elite | 37.548 ms | 1 - 1 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 51.139 ms | 1 - 480 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 475.074 ms | 181 - 186 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 31.523 ms | 1 - 6 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.292 ms | 2 - 7 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® QCS8450 | 51.139 ms | 1 - 480 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 38.952 ms | 1 - 6 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 37.548 ms | 1 - 1 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 748.536 ms | 102 - 460 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 252.959 ms | 159 - 514 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 18.859 ms | 0 - 407 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 252.959 ms | 159 - 514 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 12.086 ms | 1 - 397 MB | NPU
| prop_forward_1 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 17.695 ms | 1 - 402 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 15.689 ms | 0 - 402 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 19.276 ms | 0 - 397 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® X2 Elite | 16.752 ms | 0 - 0 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® X Elite | 41.378 ms | 0 - 0 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 54.241 ms | 0 - 460 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 36.155 ms | 0 - 4 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 39.728 ms | 0 - 3 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® QCS8450 | 54.241 ms | 0 - 460 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 44.032 ms | 2 - 5 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 41.378 ms | 0 - 0 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 19.276 ms | 0 - 397 MB | NPU
| prop_forward_1 | QNN_DLC | float | Qualcomm® SA8295P | 50.789 ms | 0 - 419 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 14.536 ms | 0 - 406 MB | NPU
| prop_forward_1 | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.26 ms | 0 - 415 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.825 ms | 1 - 401 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 20.048 ms | 0 - 385 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 16.078 ms | 1 - 1 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® X Elite | 37.946 ms | 1 - 1 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 50.787 ms | 1 - 453 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 31.795 ms | 1 - 5 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.683 ms | 1 - 5 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 50.787 ms | 1 - 453 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 39.416 ms | 3 - 7 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 37.946 ms | 1 - 1 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 20.048 ms | 0 - 385 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Qualcomm® SA8295P | 43.839 ms | 1 - 400 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 11.972 ms | 0 - 357 MB | NPU
| prop_forward_1 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 19.827 ms | 1 - 364 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.948 ms | 6 - 427 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 19.04 ms | 8 - 424 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® X2 Elite | 15.522 ms | 7 - 7 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® X Elite | 38.946 ms | 7 - 7 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 55.409 ms | 8 - 477 MB | NPU
| prop_forward_2 | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 34.265 ms | 6 - 10 MB | NPU
| prop_forward_2 | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 37.935 ms | 6 - 217 MB | NPU
| prop_forward_2 | ONNX | float | Qualcomm® QCS8450 | 55.409 ms | 8 - 477 MB | NPU
| prop_forward_2 | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 43.642 ms | 7 - 11 MB | NPU
| prop_forward_2 | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 38.946 ms | 7 - 7 MB | NPU
| prop_forward_2 | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 19.04 ms | 8 - 424 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 14.329 ms | 8 - 428 MB | NPU
| prop_forward_2 | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.45 ms | 8 - 439 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.928 ms | 2 - 425 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 18.831 ms | 0 - 411 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® X2 Elite | 15.23 ms | 2 - 2 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® X Elite | 37.196 ms | 2 - 2 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 51.013 ms | 2 - 480 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 467.441 ms | 181 - 185 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 31.59 ms | 2 - 7 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.378 ms | 0 - 8 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® QCS8450 | 51.013 ms | 2 - 480 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 37.993 ms | 2 - 6 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 37.196 ms | 2 - 2 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 731.819 ms | 87 - 446 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 254.555 ms | 170 - 525 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 18.831 ms | 0 - 411 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 254.555 ms | 170 - 525 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 11.994 ms | 2 - 437 MB | NPU
| prop_forward_2 | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 17.792 ms | 2 - 401 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 15.678 ms | 0 - 413 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 19.685 ms | 0 - 410 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® X2 Elite | 16.786 ms | 0 - 0 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® X Elite | 39.332 ms | 0 - 0 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 54.279 ms | 0 - 458 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 35.478 ms | 0 - 4 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 37.987 ms | 0 - 3 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® QCS8450 | 54.279 ms | 0 - 458 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 43.119 ms | 2 - 5 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 39.332 ms | 0 - 0 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 19.685 ms | 0 - 410 MB | NPU
| prop_forward_2 | QNN_DLC | float | Qualcomm® SA8295P | 51.859 ms | 0 - 422 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 16.07 ms | 0 - 415 MB | NPU
| prop_forward_2 | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 19.305 ms | 0 - 425 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 14.617 ms | 2 - 399 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 18.721 ms | 0 - 384 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 16.175 ms | 1 - 1 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® X Elite | 37.31 ms | 1 - 1 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 51.157 ms | 1 - 450 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 31.893 ms | 2 - 6 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 36.152 ms | 2 - 16 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 51.157 ms | 1 - 450 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 38.9 ms | 3 - 7 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 37.31 ms | 1 - 1 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 18.721 ms | 0 - 384 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Qualcomm® SA8295P | 43.666 ms | 2 - 401 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 11.865 ms | 1 - 401 MB | NPU
| prop_forward_2 | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 17.901 ms | 2 - 375 MB | NPU
| reconstruction | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 1.044 ms | 1 - 139 MB | NPU
| reconstruction | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 1.383 ms | 0 - 141 MB | NPU
| reconstruction | ONNX | float | Snapdragon® X2 Elite | 1.263 ms | 8 - 8 MB | NPU
| reconstruction | ONNX | float | Snapdragon® X Elite | 2.395 ms | 8 - 8 MB | NPU
| reconstruction | ONNX | float | Snapdragon® 8 Gen 1 Mobile | 3.898 ms | 3 - 54 MB | NPU
| reconstruction | ONNX | float | Qualcomm® Dragonwing™ IQ-8275 | 4.569 ms | 7 - 11 MB | NPU
| reconstruction | ONNX | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 2.279 ms | 2 - 5 MB | NPU
| reconstruction | ONNX | float | Qualcomm® QCS8450 | 3.898 ms | 3 - 54 MB | NPU
| reconstruction | ONNX | float | Qualcomm® Dragonwing™ IQ-9075 | 3.973 ms | 8 - 11 MB | NPU
| reconstruction | ONNX | float | Qualcomm® Dragonwing™ IQ-X7181 | 2.395 ms | 8 - 8 MB | NPU
| reconstruction | ONNX | float | Qualcomm® Dragonwing™ Q-8750 | 1.383 ms | 0 - 141 MB | NPU
| reconstruction | ONNX | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 1.007 ms | 3 - 34 MB | NPU
| reconstruction | ONNX | float | Snapdragon® 8 Elite Gen 6 Mobile | 1.034 ms | 3 - 138 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.315 ms | 1 - 31 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 0.437 ms | 0 - 34 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® X2 Elite | 0.365 ms | 1 - 1 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® X Elite | 0.738 ms | 1 - 1 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® 8 Gen 1 Mobile | 1.218 ms | 1 - 49 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 3.639 ms | 1 - 6 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 0.87 ms | 0 - 5 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.745 ms | 1 - 4 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® QCS8450 | 1.218 ms | 1 - 49 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 0.775 ms | 0 - 5 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 0.738 ms | 1 - 1 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-6690 | 11.482 ms | 0 - 136 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-7790 | 1.092 ms | 0 - 135 MB | NPU
| reconstruction | ONNX | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 0.437 ms | 0 - 34 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® 7 Gen 4 Mobile | 1.092 ms | 0 - 135 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.299 ms | 1 - 32 MB | NPU
| reconstruction | ONNX | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 0.307 ms | 0 - 30 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 1.036 ms | 0 - 137 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® 8 Elite For Galaxy Mobile | 1.355 ms | 0 - 135 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® X2 Elite | 1.567 ms | 0 - 0 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® X Elite | 2.591 ms | 0 - 0 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® 8 Gen 1 Mobile | 3.807 ms | 0 - 51 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-8275 | 4.491 ms | 0 - 4 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 2.264 ms | 0 - 1 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® QCS8450 | 3.807 ms | 0 - 51 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-9075 | 3.877 ms | 2 - 5 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® Dragonwing™ IQ-X7181 | 2.591 ms | 0 - 0 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® Dragonwing™ Q-8750 | 1.355 ms | 0 - 135 MB | NPU
| reconstruction | QNN_DLC | float | Qualcomm® SA8295P | 4.368 ms | 0 - 26 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.987 ms | 0 - 30 MB | NPU
| reconstruction | QNN_DLC | float | Snapdragon® 8 Elite Gen 6 Mobile | 1.059 ms | 0 - 135 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 0.308 ms | 1 - 28 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® 8 Elite For Galaxy Mobile | 0.432 ms | 0 - 27 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® X2 Elite | 0.467 ms | 1 - 1 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® X Elite | 0.818 ms | 1 - 1 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® 8 Gen 1 Mobile | 1.11 ms | 1 - 43 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-8275 | 0.818 ms | 1 - 5 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS8550 (Proxy) | 0.723 ms | 1 - 12 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® QCS8450 | 1.11 ms | 1 - 43 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-9075 | 0.783 ms | 2 - 6 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ IQ-X7181 | 0.818 ms | 1 - 1 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ Q-8750 | 0.432 ms | 0 - 27 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Qualcomm® SA8295P | 1.451 ms | 0 - 26 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® 8 Elite Extreme Gen 6 Mobile | 0.309 ms | 0 - 29 MB | NPU
| reconstruction | QNN_DLC | w8a8 | Snapdragon® 8 Elite Gen 6 Mobile | 0.32 ms | 1 - 29 MB | NPU

## License
* The license for the original implementation of BasicVSR-PlusPlus can be found
  [here](https://github.com/ckkelvinchan/BasicVSR_PlusPlus/blob/master/LICENSE).

## References
* [BasicVSR++: Improving Video Super-Resolution with Enhanced Propagation and Alignment](https://arxiv.org/abs/2104.13371)
* [Source Model Implementation](https://github.com/ckkelvinchan/BasicVSR_PlusPlus)

## Community
* Join [our AI Hub Slack community](https://aihub.qualcomm.com/community/slack) to collaborate, post questions and learn more about on-device AI.
* For questions or feedback please [reach out to us](mailto:ai-hub-support@qti.qualcomm.com).
