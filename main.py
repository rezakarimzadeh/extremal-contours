from src.utils import ImagePreparer, save_img, plot_save_results
from src.torch_models import build_logits_embedder
from src.extremal_contours import ExtremalContour
import os
from PIL import Image
from pathlib import Path
import numpy as np
from argparse import ArgumentParser

def perform_extremal_contours(model_name: str, image_dir: Path, save_dir: Path):
    image_preparer = ImagePreparer(model_name)
    model = build_logits_embedder(model_name, pretrained=True, freeze=True, only_logits=False)
    inferer = ExtremalContour(model, steps=5000, k_fourier=5, patience=1000)

    pil = Image.open(image_dir).convert('RGB')
    image_file = image_preparer(pil)  # HWC in [0,1]

    extremal_contours_output = inferer(image_file)

    if save_dir is not None:
        save_path_img = Path.joinpath(save_dir, image_dir.stem)
        os.makedirs(save_path_img, exist_ok=True)
        img = image_file.squeeze().permute(1,2,0).cpu().numpy().copy()
        img_u8 = ((img - img.min()) / (img.max() - img.min() + 1e-5) * 255.0).astype(np.uint8)

        plot_save_results(img_u8,
                     extremal_contours_output,
                     save_path=save_path_img)
        
        save_img(extremal_contours_output['initial_mask'], Path.joinpath(save_path_img, "initial_extremal_contour.png"))
        save_img(extremal_contours_output['final_mask'], Path.joinpath(save_path_img, "final_extremal_contour.png"))
        save_img(img_u8, Path.joinpath(save_path_img, "original_img.png"))

    return extremal_contours_output


def main():
    parser = ArgumentParser()
    parser.add_argument('--model_name', type=str, default='vit_small_patch16_224.dino', help="deep model name for feature extraction")
    parser.add_argument('--image_path', type=str, default="./images/ILSVRC2012_val_00000217.JPEG", help="path to input image")
    parser.add_argument('--save_dir', type=str, default="./xai_results", help="directory to save results")
    args = parser.parse_args()
    extremal_contours_output = perform_extremal_contours(model_name=args.model_name,
                               image_dir=Path(args.image_path),
                               save_dir=Path(args.save_dir) if args.save_dir is not None else None)



if __name__ == "__main__":
    main()

