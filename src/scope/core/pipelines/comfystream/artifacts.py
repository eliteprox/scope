from pathlib import Path

from scope.server.artifacts import DirectDownloadArtifact

WORKSPACE = Path.home() / "ComfyUI"


# Helper to build absolute paths under the ComfyUI workspace
def _p(relative: str) -> str:
    return str(WORKSPACE / relative)


# Model artifacts converted from docs/configs/models.yaml and models-ipadapter.yaml
COMFYSTREAM_ARTIFACTS = [
    # Base / core models
    DirectDownloadArtifact(
        url="https://civitai.com/api/download/models/128713?type=Model&format=SafeTensor&size=pruned&fp=fp16",
        dest_path=_p("models/checkpoints/SD1.5/dreamshaper-8.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/aaronb/dreamshaper-8-dmd-1kstep/resolve/main/diffusion_pytorch_model.safetensors",
        dest_path=_p("models/unet/dreamshaper-8-dmd-1kstep.safetensors"),
        extra_files=[
            {
                "url": "https://huggingface.co/aaronb/dreamshaper-8-dmd-1kstep/raw/main/config.json",
                "dest_path": _p("models/unet/dreamshaper-8-dmd-1kstep.json"),
            }
        ],
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors",
        dest_path=_p("models/checkpoints/SD1.5/sd_turbo.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/Lykon/dreamshaper-8/resolve/main/text_encoder/model.fp16.safetensors",
        dest_path=_p("models/text_encoders/CLIPText/model.fp16.safetensors"),
    ),
    # IP-Adapter set
    DirectDownloadArtifact(
        url="https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus_sd15.safetensors",
        dest_path=_p("models/ipadapter/ip-adapter-plus_sd15.safetensors"),
        extra_files=[
            {
                "url": "https://huggingface.co/h94/IP-Adapter/resolve/main/models/ip-adapter-plus_sd15.bin",
                "dest_path": _p("models/ipadapter/ip-adapter-plus_sd15.bin"),
            }
        ],
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors",
        dest_path=_p("models/ipadapter/image_encoder/model.safetensors"),
        extra_files=[
            {
                "url": "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/config.json",
                "dest_path": _p("models/ipadapter/image_encoder/config.json"),
            }
        ],
    ),
    # LoRAs / VAEs
    DirectDownloadArtifact(
        url="https://huggingface.co/artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5/resolve/ab43d9e2cf8c9240189f01e9cdc4ca341362500c/PixelArtRedmond15V-PixelArt-PIXARFK.safetensors",
        dest_path=_p("models/loras/SD1.5/PixelArt.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://civitai.com/api/download/models/276570?type=Model&format=SafeTensor",
        dest_path=_p("models/loras/SD1.5/ral-chrome-sd15.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/Livepeer-Studio/comfystream_loras/resolve/main/ral-polygon-sd15.safetensors",
        dest_path=_p("models/loras/SD1.5/ral-polygon-sd15.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/madebyollin/taesd/resolve/main/taesd_decoder.safetensors",
        dest_path=_p("models/vae_approx/taesd_decoder.safetensors"),
        extra_files=[
            {
                "url": "https://huggingface.co/madebyollin/taesd/resolve/main/taesd_encoder.safetensors",
                "dest_path": _p("models/vae_approx/taesd_encoder.safetensors"),
            }
        ],
    ),
    # ControlNet / utility models
    DirectDownloadArtifact(
        url="https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors/resolve/main/control_v11f1p_sd15_depth_fp16.safetensors",
        dest_path=_p("models/controlnet/control_v11f1p_sd15_depth_fp16.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/CrucibleAI/ControlNetMediaPipeFace/resolve/main/control_v2p_sd15_mediapipe_face.safetensors",
        dest_path=_p("models/controlnet/control_v2p_sd15_mediapipe_face.safetensors"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/EmmaJohnson311/outfitToOutfit/resolve/main/outfitToOutfit_v20_sd15.safetensors",
        dest_path=_p("models/controlnet/outfitToOutfit_v20.safetensors"),
    ),
    # Depth Anything / ONNX assets
    DirectDownloadArtifact(
        url="https://huggingface.co/yuvraj108c/Depth-Anything-2-Onnx/resolve/main/depth_anything_v2_vitb.onnx?download=true",
        dest_path=_p("models/tensorrt/depth-anything/depth_anything_vitl14.onnx"),
    ),
    DirectDownloadArtifact(
        url="https://huggingface.co/yuvraj108c/Depth-Anything-2-Onnx/resolve/main/depth_anything_v2_vitl.onnx?download=true",
        dest_path=_p("models/tensorrt/depth-anything/depth_anything_v2_vitl.onnx"),
    ),
    # LivePortrait ONNX + JoyVASA support files
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/warping_spade-fix.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/warping_spade-fix.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/motion_extractor.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/motion_extractor.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/landmark.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/landmark.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/retinaface_det_static.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/retinaface_det_static.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/face_2dpose_106_static.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/face_2dpose_106_static.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/appearance_feature_extractor.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/appearance_feature_extractor.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/stitching.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/stitching.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/stitching_eye.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/stitching_eye.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/warmshao/FasterLivePortrait/resolve/main/liveportrait_onnx/stitching_lip.onnx?download=true",
    #     dest_path=_p("models/liveportrait_onnx/stitching_lip.onnx"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/jdh-algo/JoyVASA/resolve/main/motion_generator/motion_generator_hubert_chinese.pt?download=true",
    #     dest_path=_p("models/liveportrait_onnx/joyvasa_models/motion_generator_hubert_chinese.pt"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/TencentGameMate/chinese-hubert-base/resolve/main/chinese-hubert-base-fairseq-ckpt.pt?download=true",
    #     dest_path=_p("models/liveportrait_onnx/joyvasa_models/chinese-hubert-base-fairseq-ckpt.pt"),
    # ),
    # DirectDownloadArtifact(
    #     url="https://huggingface.co/jdh-algo/JoyVASA/resolve/main/motion_template/motion_template.pkl?download=true",
    #     dest_path=_p("models/liveportrait_onnx/joyvasa_models/motion_template.pkl"),
    # ),
    # HuggingFace repo example (if future multi-file fetch is needed)
    # HuggingfaceRepoArtifact can be used here if we need directories instead of single files.
]
