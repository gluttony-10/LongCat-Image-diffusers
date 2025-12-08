import os
import gc
import math
from mmgp import offload
import torch
import numpy as np
import gradio as gr
import socket
import psutil
import random
import argparse
import datetime
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models import AutoencoderKL
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
from longcat_image.models import LongCatImageTransformer2DModel
from longcat_image.pipelines import LongCatImageEditPipeline, LongCatImagePipeline


parser = argparse.ArgumentParser() 
parser.add_argument("--server_name", type=str, default="127.0.0.1", help="IP地址，局域网访问改为0.0.0.0")
parser.add_argument("--server_port", type=int, default=7891, help="使用端口")
parser.add_argument("--share", action="store_true", help="是否启用gradio共享")
parser.add_argument("--mcp_server", action="store_true", help="是否启用mcp服务")
parser.add_argument("--compile", action="store_true", help="是否启用compile加速")
parser.add_argument("--res_vram", type=int, default=2000, help="显存保留，单位MB。数值越大，占用显存越小，速度越慢")
args = parser.parse_args()

print(" 启动中，请耐心等待 bilibili@十字鱼 https://space.bilibili.com/893892")
print(f'\033[32mPytorch版本：{torch.__version__}\033[0m')
if torch.cuda.is_available():
    device = "cuda" 
    print(f'\033[32m显卡型号：{torch.cuda.get_device_name()}\033[0m')
    total_vram_in_gb = torch.cuda.get_device_properties(0).total_memory / 1073741824
    print(f'\033[32m显存大小：{total_vram_in_gb:.2f}GB\033[0m')
    mem = psutil.virtual_memory()
    print(f'\033[32m内存大小：{mem.total/1073741824:.2f}GB\033[0m')
    if torch.cuda.get_device_capability()[0] >= 8:
        print(f'\033[32m支持BF16\033[0m')
        dtype = torch.bfloat16
    else:
        print(f'\033[32m不支持BF16，尝试使用FP32\033[0m')
        dtype = torch.float32
else:
    print(f'\033[32mCUDA不可用，请检查\033[0m')
    device = "cpu"

os.makedirs("outputs", exist_ok=True)
repo_id = "./models/LongCat-Image-diffusers"
budgets = int(torch.cuda.get_device_properties(0).total_memory/1048576 - args.res_vram)
stop_generation = False
mode_loaded = None
pipe = None
mmgp = None
prompt_cache = None
negative_prompt_cache = None
image_loaded = None


def load_model(mode):
    global pipe, mmgp
    """text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        repo_id, 
        subfolder="text_encoder", 
        torch_dtype=dtype, 
    )
    transformer = LongCatImageTransformer2DModel.from_pretrained(
        repo_id, 
        subfolder="transformer", 
        torch_dtype=dtype, 
    )"""
    text_encoder = offload.fast_load_transformers_model(
        f"{repo_id}/text_encoder/mmgp.safetensors",
        do_quantize=False,
        modelClass=Qwen2_5_VLForConditionalGeneration,
        forcedConfigPath=f"{repo_id}/text_encoder/config.json",
    )
    text_processor = Qwen2_5_VLProcessor.from_pretrained(repo_id, subfolder="tokenizer", use_fast=False)
    tokenizer = text_processor.tokenizer
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(repo_id, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(repo_id, subfolder="vae", torch_dtype=dtype)
    if mode == "t2i":
        if pipe is not None:
            mmgp.release()
        transformer = offload.fast_load_transformers_model(
            f"{repo_id}/transformer/mmgp.safetensors",
            do_quantize=False,
            modelClass=LongCatImageTransformer2DModel,
            forcedConfigPath=f"{repo_id}/transformer/config.json",
        )
        pipe = LongCatImagePipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_processor=text_processor,
            transformer=transformer,
        )
    elif mode == "edit":
        if pipe is not None:
            mmgp.release()
        transformer = offload.fast_load_transformers_model(
            f"{repo_id}/transformer/mmgp2.safetensors",
            do_quantize=False,
            modelClass=LongCatImageTransformer2DModel,
            forcedConfigPath=f"{repo_id}/transformer/config.json",
        )
        pipe = LongCatImageEditPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_processor=text_processor,
            transformer=transformer,
        )
    mmgp = offload.all(
        pipe, 
        pinnedMemory= ["text_encoder", "transformer"],
        budgets={'*': budgets}, 
        extraModelsToQuantize = ["text_encoder"],
        compile=True if args.compile else False,
    )
    if torch.cuda.get_device_capability()[0] >= 8:
        pipe.transformer.set_attention_backend("flash")
    else:
        pipe.transformer.set_attention_backend("native")
    """offload.save_model(
        model=pipe.text_encoder, 
        file_path=f"{repo_id}/text_encoder/mmgp.safetensors", 
        config_file_path=f"{repo_id}/text_encoder/config.json",
    )
    offload.save_model(
        model=pipe.transformer, 
        file_path=f"{repo_id}/transformer/mmgp2.safetensors", 
        config_file_path=f"{repo_id}/transformer/config.json",
    )"""
    
# 解决冲突端口（感谢licyk酱提供的代码~）
def find_port(port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        if s.connect_ex(("localhost", port)) == 0:
            print(f"端口 {port} 已被占用，正在寻找可用端口...")
            return find_port(port=port + 1)
        else:
            return port
        

def exchange_width_height(width, height):
    return height, width, "✅ 宽高交换完毕"


def adjust_width_height(image):
    image_width, image_height = image.size
    vae_width, vae_height = calculate_dimensions(1024*1024, image_width / image_height)
    calculated_height = vae_height // 32 * 32
    calculated_width = vae_width // 32 * 32
    return int(calculated_width), int(calculated_height), "✅ 根据图片调整宽高"


def calculate_dimensions(target_area, ratio):
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    width = round(width / 32) * 32
    height = round(height / 32) * 32
    return width, height


def stop_generate():
    global stop_generation
    stop_generation = True
    return "🛑 等待生成中止"


def scale_resolution_1_5(width, height):
    """
    将宽度和高度都放大1.5倍，并按照16的倍数向下取整
    """
    new_width = int(width * 1.5) // 16 * 16
    new_height = int(height * 1.5) // 16 * 16
    return new_width, new_height, "✅ 分辨率已调整为1.5倍"


def generate_t2i(
    prompt, 
    negative_prompt,
    width, 
    height, 
    num_inference_steps, 
    batch_images, 
    seed_param, 
):
    global stop_generation, mode_loaded, prompt_cache, negative_prompt_cache, prompt_embeds, prompt_embeds_mask, negative_prompt_embeds, negative_prompt_embeds_mask, image_loaded
    if mode_loaded != "t2i":
        load_model("t2i")
        mode_loaded = "t2i"
    results = []
    if seed_param < 0:
        seed = random.randint(0, np.iinfo(np.int32).max)
    else:
        seed = seed_param
    for i in range(batch_images):
        if stop_generation:
            stop_generation = False
            yield results, f"✅ 生成已中止，最后种子数{seed+i-1}"
            break
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"outputs/{timestamp}.png"
        output = pipe(
            prompt=prompt, 
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps, 
            guidance_scale=4.5, 
            generator=torch.Generator().manual_seed(seed+i),
            #enable_prompt_rewrite=False,
        )
        image = output.images[0]
        image.save(filename)
        results.append(image)
        yield results, f"种子数{seed+i}，保存地址{filename}"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def generate_edit(
    edit_image,
    prompt, 
    negative_prompt,
    num_inference_steps, 
    batch_images, 
    seed_param, 
):
    global stop_generation, mode_loaded, prompt_cache, negative_prompt_cache, prompt_embeds, prompt_embeds_mask, negative_prompt_embeds, negative_prompt_embeds_mask, image_loaded
    if mode_loaded != "edit":
        load_model("edit")
        mode_loaded = "edit"
    results = []
    if seed_param < 0:
        seed = random.randint(0, np.iinfo(np.int32).max)
    else:
        seed = seed_param
    for i in range(batch_images):
        if stop_generation:
            stop_generation = False
            yield results, f"✅ 生成已中止，最后种子数{seed+i-1}"
            break
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"outputs/{timestamp}.png"
        output = pipe(
            image=edit_image,
            prompt=prompt, 
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps, 
            guidance_scale=4.5, 
            generator=torch.Generator().manual_seed(seed+i),
            #prompt_embeds=prompt_embeds,
            #negative_prompt_embeds=negative_prompt_embeds,
        )
        image = output.images[0]
        image.save(filename)
        results.append(image)
        yield results, f"种子数{seed+i}，保存地址{filename}"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    

with gr.Blocks(title="LongCat-Image-diffusers", theme=gr.themes.Soft(font=[gr.themes.GoogleFont("IBM Plex Sans")])) as demo:
    gr.Markdown("""
            <div>
                <h2 style="font-size: 30px;text-align: center;">LongCat-Image-diffusers</h2>
            </div>
            <div style="text-align: center;">
                十字鱼
                <a href="https://space.bilibili.com/893892">🌐bilibili</a> 
                |LongCat-Image-diffusers
                <a href="https://github.com/gluttony-10/LongCat-Image-diffusers">🌐github</a> 
            </div>
            <div style="text-align: center; font-weight: bold; color: red;">
                ⚠️ 该演示仅供学术研究和体验使用。
            </div>
            """)
    with gr.Tabs():
        with gr.TabItem("文生图"):
            with gr.Row():
                with gr.Column():
                    prompt_t2i = gr.Textbox(label="提示词", placeholder="请输入提示词...")
                    negative_prompt_t2i = gr.Textbox(label="负面提示词", placeholder="请输入负面提示词...")
                    generate_button_t2i = gr.Button("🖼️ 开始生成", variant='primary')
                    with gr.Accordion("参数设置", open=True):
                        with gr.Row():
                            width_t2i = gr.Slider(label="宽度", minimum=256, maximum=2048, step=16, value=1024)
                            height_t2i = gr.Slider(label="高度", minimum=256, maximum=2048, step=16, value=1024)
                        with gr.Row():
                            exchange_button_t2i = gr.Button("🔄 交换宽高")
                            scale_1_5_button_t2i = gr.Button("1.5倍分辨率")
                        batch_images_t2i = gr.Slider(label="批量生成", minimum=1, maximum=100, step=1, value=1)
                        num_inference_steps_t2i = gr.Slider(label="采样步数（推荐50步）", minimum=1, maximum=100, step=1, value=28)
                        seed_param_t2i = gr.Number(label="种子，请输入自然数，-1为随机", value=-1)
                with gr.Column():
                    info_t2i = gr.Textbox(label="提示信息", interactive=False)
                    image_output_t2i = gr.Gallery(label="生成结果", interactive=False)
                    stop_button_t2i = gr.Button("中止生成", variant="stop")
        with gr.TabItem("图像编辑"):
            with gr.Row():
                with gr.Column():
                    image_edit = gr.Image(label="输入编辑图片", type="pil", height=300)
                    prompt_edit = gr.Textbox(label="提示词", placeholder="请输入提示词...")
                    negative_prompt_edit = gr.Textbox(label="负面提示词", placeholder="请输入负面提示词...")
                    generate_button_edit = gr.Button("🖼️ 开始生成", variant='primary')
                    with gr.Accordion("参数设置", open=True):
                        batch_images_edit = gr.Slider(label="批量生成", minimum=1, maximum=100, step=1, value=1)
                        num_inference_steps_edit = gr.Slider(label="采样步数（推荐50步）", minimum=1, maximum=100, step=1, value=28)
                        seed_param_edit = gr.Number(label="种子，请输入自然数，-1为随机", value=-1)
                with gr.Column():
                    info_edit = gr.Textbox(label="提示信息", interactive=False)
                    image_output_edit = gr.Gallery(label="生成结果", interactive=False)
                    stop_button_edit = gr.Button("中止生成", variant="stop")
    # 文生图
    gr.on(
        triggers=[generate_button_t2i.click, prompt_t2i.submit],
        fn = generate_t2i,
        inputs = [
            prompt_t2i,
            negative_prompt_t2i,
            width_t2i,
            height_t2i,
            num_inference_steps_t2i,
            batch_images_t2i,
            seed_param_t2i,
        ],
        outputs = [image_output_t2i, info_t2i]
    )
    exchange_button_t2i.click(
        fn=exchange_width_height, 
        inputs=[width_t2i, height_t2i], 
        outputs=[width_t2i, height_t2i, info_t2i]
    )
    scale_1_5_button_t2i.click(
        fn=scale_resolution_1_5,
        inputs=[width_t2i, height_t2i],
        outputs=[width_t2i, height_t2i, info_t2i]
    )
    stop_button_t2i.click(
        fn=stop_generate, 
        inputs=[], 
        outputs=[info_t2i]
    )
    # 图像编辑
    gr.on(
        triggers=[generate_button_edit.click, prompt_edit.submit],
        fn = generate_edit,
        inputs = [
            image_edit,
            prompt_edit,
            negative_prompt_edit,
            num_inference_steps_edit,
            batch_images_edit,
            seed_param_edit,
        ],
        outputs = [image_output_edit, info_edit]
    )
    stop_button_edit.click(
        fn=stop_generate, 
        inputs=[], 
        outputs=[info_edit]
    )

if __name__ == "__main__": 
    demo.launch(
        server_name=args.server_name, 
        server_port=find_port(args.server_port),
        share=args.share, 
        mcp_server=args.mcp_server,
        inbrowser=True,
    )