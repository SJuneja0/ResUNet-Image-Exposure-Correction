import exposuredataset
import run_batch_pipeline

class ValidateSift:
    def  __init__(self):
        pass

    # Loss Functions
    def psnr_loss(self, model_output, gt_img):
        mse = F.mse_loss(model_output, gt_img)
        mse = torch.clamp(mse, min=1e-10)
        psnr = 20 * torch.log10(self.psnr_max_value / torch.sqrt(mse))
        return -psnr

    def ssim_loss(self, model_output, gt_img):
        score = ssim(model_output, gt_img)
        return 1-score

    def lpips_loss(self, model_output, gt_img):
        return self.lpips_fn(model_output, gt_img)

    def validate(self, model, validation_dataloader):
        model.eval()

        # Init Variables
        psnr_total_score = 0
        ssim_total_score = 0
        lpips_total_score = 0
        n = 0

        with torch.no_grad():
            print("VALIDATING MODEL")
            for input_img, gt_img in tqdm(validation_dataloader):
                input_img = input_img.to(self.device, non_blocking=True)
                gt_img = gt_img.to(self.device, non_blocking=True)
                model_output = model(input_img)

                # PSNR
                psnr_score = -self.psnr_loss(model_output, gt_img)
                psnr_total_score += psnr_score.item()
                # SSIM
                ssim_score = 1 - self.ssim_loss(model_output, gt_img)
                ssim_total_score += ssim_score.item()
                # LPIPS
                lpips_score = self.lpips_loss(model_output, gt_img)
                lpips_total_score += lpips_score.mean().item()
                n += 1
            
        psnr_avg_score = psnr_total_score / n
        ssim_avg_score = ssim_total_score / n
        lpips_avg_score = lpips_total_score / n
        print(f'PSNR Average Score: {psnr_avg_score}')
        print(f'SSIM Average Score: {ssim_avg_score}')
        print(f'LPIPS Average Score: {lpips_avg_score}')

        return {"psnr": psnr_avg_score, "ssim": ssim_avg_score, "lpips": lpips_avg_score, "counter": n}
    

if __name__ == "__main__":
    args = parse_args()
    
    # Processing directory: inside input_dir
    processing_dir = input_dir / "Processing_images_Laplacian"
    pipeline = SIFT_image_process()
    pipeline.ensure_directory(processing_dir)
    
    # Final output directory: for final results only
    final_output_dir = Path(args.output_dir)
    pipeline.ensure_directory(final_output_dir)
    
    print(f"[Searching] Searching for image files in {input_dir}...")
    image_files = pipeline.find_all_images(input_dir, recursive=not args.no_recursive)
    
    if not image_files:
        print(f"[Warning] No image files found: {input_dir}")
        print(f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}")
        sys.exit(1)
    
    print(f"[Found] Found {len(image_files)} image files.")
    print(f"[Processing Directory] {processing_dir}")
    print(f"[Final Output Directory] {final_output_dir}")
    
    stops = DEFAULT_STOPS
    print(f"[Config] EV stops: {stops}")
    
    success_count = 0
    fail_count = 0
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing...")
        
        pipeline = SIFT_image_process(stops=stops)
        success = pipeline.process_single_image(
            image_path=image_path,
            input_root_dir=input_dir,
            processing_dir=processing_dir,
            final_output_dir=final_output_dir,
            stops=stops,
            reuse_exposures=args.reuse_exposures,
            skip_sift=args.skip_sift,
            skip_overlay=args.skip_overlay,
            patch_size=args.patch_size,
            ref_idx=args.ref_idx,
            tolerance=args.tolerance,
        )
    

