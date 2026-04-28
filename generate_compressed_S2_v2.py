import os
import glob
import torch
import torch.nn.functional as F
import numpy as np
import rasterio
from collections import defaultdict
from tqdm import tqdm

import lpips
from pytorch_msssim import ms_ssim

# from compress_ai.models.interact import CompNet_TimeBatch_SPIM_gate
from rasterio.warp import transform
from diffusers import FlowMatchEulerDiscreteScheduler
from safetensors.torch import load_file
from diffusers import ZImageTransformer2DModel
from src.models.z_image.model_v12 import Z_Transformer
from HL_CompNet.model.interact import CompNet_TimeBatch_SPIM_final
from HL_CompNet.model.AutoEncoder_kl_v2 import AutoencoderKL
from src.utils.vectorize import load_z_image_text_processer, encode_prompt
from src.utils.freq_infer import batch_tiff_reconstruction
from src.utils.metadata import MetaData

class AverageMeter:
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b, reduction="mean")
    return -10 * torch.log10(mse)

def calculate_lpips(lpips_fn, img1, img2):
    img1_in = img1[:, [4, 3, 2], :, :]
    img2_in = img2[:, [4, 3, 2], :, :]
    distance = lpips_fn(img1_in, img2_in)
    return distance.mean()

@torch.no_grad()
def main():
    input_dir = "./datasets/SC_downtask_demo_data/sentinel2"
    output_dir = "./datasets/SC_downtask_demo_data/downstrem_syn_s2"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    comp_ckpt = "ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar"
    vae_ckpt = "ckpts/epoch_000216_rec_0.098318.ckpt"
    pretrained_model_name_or_path = "./z_image"
    model_ckpt = "ckpts/checkpoint-560000"
    
    mean = np.array([944.88519, 1178.714, 1166.3408, 2642.118, 1554.8659, 2327.459, 2626.994, 2784.6158, 2044.1497, 1394.6137, 867.77734, 3110.5913], dtype=np.float32)
    std = np.array([1295.4216, 1209.0806, 1253.4716, 1322.4412, 1282.0931, 1259.2684, 1324.4932, 1385.648, 1213.4869, 1071.5849, 1377.5326, 2491.495], dtype=np.float32)

    print("Loading Model and LPIPS net...")


    latent_mean = torch.tensor([
       -0.4071, -0.3410, -0.5936, 0.7223, 2.4129, 1.8060, -0.0169, -0.2507,
        0.6652, -1.2456, 0.8975, 1.1636, 0.6209, -1.1012, -0.2767, 2.2145
    ]).to(device).view(1, -1, 1, 1)
    latent_std = torch.tensor([
        4.7882, 3.7170, 4.9657, 2.9905, 6.7911, 3.5207, 4.6405, 4.8393,
        3.1742, 3.5015, 3.5658, 4.4390, 5.2962, 4.5084, 3.2202, 5.2811
    ]).to(device).view(1, -1, 1, 1)

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(pretrained_model_name_or_path, subfolder="scheduler")

    text_tokenizer, text_encoder = load_z_image_text_processer(
        pretrained_model_name_or_path,
        device=device,
        torch.float32
    )

    transformer = ZImageTransformer2DModel.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="transformer",)
    transformer = Z_Transformer(
        transformer, num_metadata=4, use_cond=True
    ).to(device)

    # Load MMDiT checkpoint
    transformer_ckpt = os.path.join(model_ckpt, "model.safetensors")
    model_state_dict = load_file(transformer_ckpt)
    transformer.load_state_dict(
        model_state_dict, strict=True
    )
    transformer.requires_grad_(False)
    metadata_processor = MetaData(use_tensor=True)

    compresser = CompNet_TimeBatch_SPIM_final(out_channel_N=192, out_channel_M=320, lamb=8192, band=12, grid_dim=1)
    model_state_dict = torch.load(os.path.join(comp_ckpt))["state_dict"]
    model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
    model_state_dict = {k: v for k, v in model_state_dict.items() if not k.startswith("post_decoder.") or k.startswith("comp_Encoder.")}
    # model_state_dict = load_file(os.path.join(args.comp_ckpt, "model.safetensors"))
    _, others = compresser.load_state_dict(
        model_state_dict, strict=False
    )
    assert not others, f"Others key: {others}"

    eqvae_state_dict = torch.load(vae_ckpt, map_location="cpu")["state_dict"]
    vqvae_encoder = AutoencoderKL(out_channel_N=192, band=12, z_dim=16)
    missing_keys, _ = vqvae_encoder.load_state_dict(eqvae_state_dict, strict=False)
    assert not missing_keys, f"Missing_keys: {missing_keys}"
    compresser.comp_Encoder = vqvae_encoder.encoder
    compresser.quant_conv_l = vqvae_encoder.quant_conv

    vqvae_encoder = vqvae_encoder.to(device)
    compresser = compresser.to(device)
    compresser.requires_grad_(False)
    compresser.eval()
    model = compresser

    lpips_fn = lpips.LPIPS(net='alex').to(device)
    lpips_fn.eval()

    meter_bpp = AverageMeter()
    meter_mse = AverageMeter()
    meter_psnr = AverageMeter()
    meter_msssim = AverageMeter()
    meter_lpips = AverageMeter()

    print("Scanning files...")
    all_files = glob.glob(os.path.join(input_dir, "**", "*.tif"), recursive=True)
    if not all_files: return

    data_groups = defaultdict(list)
    for f in all_files:
        parts = os.path.splitext(os.path.basename(f))[0].split('_')
        if len(parts) >= 7:
            group_key = f"{parts[0]}_{parts[1]}_{parts[2]}_{parts[5]}_{parts[6]}"
            data_groups[group_key].append((f"{parts[3]}_{parts[4]}", f))

    os.makedirs(output_dir, exist_ok=True)
    tensor_mean = torch.from_numpy(mean).view(1, 1, 12, 1, 1).to(device)
    tensor_std = torch.from_numpy(std).view(1, 1, 12, 1, 1).to(device)

    pbar = tqdm(data_groups.items(), desc="Processing")
    
    for group_key, time_files in pbar:
        time_files.sort(key=lambda x: x[0])
        paths = [v[1] for v in time_files]
        
        for i in range(0, len(paths), 8):
            chunk_paths = paths[i : i+8]
            if len(chunk_paths) < 8: continue
                
            tensor_list = []
            metadata_out = []
            prompt_list = []
            for p in chunk_paths:
                with rasterio.open(p) as src:
                    base_file = os.path.basename(p)
                    prof = src.profile.copy()
                    center_x = 256
                    center_y = 256
                    longs, lats = transform(prof['crs'], 'EPSG:4326', [center_x], [center_y])
                    gsd = abs(src.res[0])

                    std_lon = longs[0]
                    std_lat = lats[0]

                    lon = std_lon if std_lon >= 0 else std_lon + 360
                    lat = std_lat + 90

                    metadata = {
                        "year": int(base_file.split("_")[3]),
                        "gsd": gsd,
                        "lon": lon,
                        "lat": lat,
                    }
                    out_meta = torch.tensor(
                        [float(metadata["lon"]), float(metadata["lat"]), float(metadata["gsd"]), float(metadata["year"])]
                    )
                    metadata_out.append(out_meta)

                    prompts = f"A satellite image at a resolution of {gsd}. The longitude, latitude is {lon:.2f}, {lat:.2f}."
                    prompt_list.append(prompts)

                    img = src.read()
                    img = np.transpose(img, (1, 2, 0))
                
                np.nan_to_num(img, nan=0.0, copy=False)
                if img.shape[-1] < 12:
                    pad = np.zeros((512, 512, 12), dtype=np.float32)
                    pad[..., :img.shape[-1]] = img
                    img = pad
                else:
                    img = img[..., :12]
                    
                img = img.astype(np.float32)
                tensor_list.append(torch.from_numpy((img - mean) / std).permute(2, 0, 1).float())
            
            # x shape: [1, 8, 12, 512, 512]
            x = torch.stack(tensor_list, dim=0).unsqueeze(0).to(device)
            metadata_out = metadata_processor.normalize(torch.stack(metadata_out, dim=0)).to(device)
            
            # recon_img, mse_loss, bpp_loss, bpp_z, bpp, *_ = model(x)
            mid_hl_out, latent_folded, bpp = model.encode_with_bpp(x)

            reconstruction = batch_tiff_reconstruction(
                transformer=transformer,
                compresser=compresser,
                meta_data=metadata_out,
                scheduler=noise_scheduler,
                prompt_embeds=encode_prompt(
                    prompt=prompt_list,
                    tokenizer=text_tokenizer,
                    text_encoder=text_encoder,
                ),
                num_inference_steps=18,
                height=512,
                width=512,
                output_type="latent",
                compress_type="hl_decom",
                cond=mid_hl_out,
            )
            reconstruction = reconstruction * latent_std + latent_mean
            reconstruction = vqvae_encoder.decode(reconstruction)
            reconstruction = reconstruction.unsqueeze(0)
            mse_loss = torch.mean((reconstruction - x) ** 2)

            recon_img = reconstruction
            meter_bpp.update(bpp.item(), 1)
            meter_mse.update(mse_loss.item(), 1)
            
            for t in range(8):
                real_t = x[0, t]       # shape: [12, 512, 512]
                rec_t = recon_img[0, t] # shape: [12, 512, 512]
                
                # 1. PSNR
                p_val = psnr(real_t, rec_t).item()
                meter_psnr.update(p_val)
                
                # 2. MS-SSIM
                s_val = ms_ssim(
                    real_t.unsqueeze(0), 
                    rec_t.unsqueeze(0), 
                    data_range=1.0
                ).item()
                meter_msssim.update(s_val)
                
                # 3. LPIPS
                l_val = calculate_lpips(lpips_fn, real_t.unsqueeze(0), rec_t.unsqueeze(0)).item()
                meter_lpips.update(l_val)
            
            pbar.set_postfix({
                "Bpp": f"{meter_bpp.avg:.3f}", 
                "PSNR": f"{meter_psnr.avg:.2f}",
                "SSIM": f"{meter_msssim.avg:.3f}"
            })

            recon_img_denorm = recon_img * tensor_std + tensor_mean
            recon_np = recon_img_denorm.squeeze(0).cpu().numpy()
            recon_np = np.clip(recon_np, 0, None).astype(np.float32)
            
            
            for t_idx, original_path in enumerate(chunk_paths):
                single_img = recon_np[t_idx] # [12, 512, 512]
                save_path = os.path.join(output_dir, os.path.basename(original_path))
                
                with rasterio.open(original_path) as src:
                    profile = src.profile
                
                profile.pop('photometric', None)
                profile.pop('nodata', None)
                profile.update(
                    driver='GTiff',
                    dtype=rasterio.float32,
                    count=12,
                    height=512,
                    width=512,
                    compress='lzw'
                )
                
                with rasterio.open(save_path, 'w', **profile) as dst:
                    dst.write(single_img)

    print("\n" + "="*50)
    print("Global Average")
    print("="*50)
    print(f"🔹 Average MSE:    {meter_mse.avg:.4f}")
    print(f"🔹 Average Bpp:    {meter_bpp.avg:.4f}")
    print(f"🔹 Average PSNR:   {meter_psnr.avg:.4f} dB")
    print(f"🔹 Average MS-SSIM: {meter_msssim.avg:.4f}")
    print(f"🔹 Average LPIPS:  {meter_lpips.avg:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()