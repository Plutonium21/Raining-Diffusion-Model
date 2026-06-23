import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from torchvision.models import vgg19, VGG19_Weights

# Import FID and KID from torchmetrics
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance


class ImageFolderDataset(Dataset):
    """Simple dataset to stream images from a directory."""
    def __init__(self, folder_path, image_size=256):
        self.folder_path = folder_path
        self.image_files = sorted([
            f for f in os.listdir(folder_path) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(), # Scales pixels to [0.0, 1.0]
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.folder_path, self.image_files[idx])
        img = Image.open(img_path).convert("RGB")
        return self.transform(img)


class VGGPerceptualLoss(nn.Module):
    """Computes Content and Style Distance profiles via a pretrained VGG-19 network."""
    def __init__(self):
        super().__init__()
        # Load the VGG19 model with the latest weights
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
        
        # Freeze parameters
        for param in vgg.parameters():
            param.requires_grad = False
            
        # Segment VGG blocks for structural and contextual representations
        self.content_layer = 22 # conv4_2: Good for global content layout structures
        self.style_layers = [4, 9, 18, 27] # conv1_2, conv2_2, conv3_2, conv4_2
        
        self.vgg_slices = nn.ModuleList()
        start = 0
        all_layers = sorted(list(set([self.content_layer] + self.style_layers)))
        
        for end in all_layers:
            self.vgg_slices.append(vgg[start:end+1])
            start = end + 1
            
        self.layer_mapping = {layer: idx for idx, layer in enumerate(all_layers)}
        
        # ImageNet normalization statistics required for VGG
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def extract_features(self, x):
        x = (x - self.mean) / self.std
        features = {}
        h = x
        for layer, idx in self.layer_mapping.items():
            h = self.vgg_slices[idx](h)
            features[layer] = h
        return features

    @staticmethod
    def compute_gram_matrix(tensor):
        b, c, h, w = tensor.size()
        features = tensor.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (c * h * w)

    def forward(self, generated, reference):
        gen_feat = self.extract_features(generated)
        ref_feat = self.extract_features(reference)
        
        # 1. Content Distance calculation (MSE of feature maps)
        content_dist = torch.mean((gen_feat[self.content_layer] - ref_feat[self.content_layer]) ** 2)
        
        # 2. Style Distance calculation (MSE of Gram matrices)
        style_dist = 0.0
        for layer in self.style_layers:
            gen_gram = self.compute_gram_matrix(gen_feat[layer])
            ref_gram = self.compute_gram_matrix(ref_feat[layer])
            style_dist += torch.mean((gen_gram - ref_gram) ** 2)
            
        return content_dist, style_dist / len(self.style_layers)


def evaluate_directories(gen_dir, ref_dir, batch_size=16, img_size=256, device="cuda"):
    print(f"\n--- Initializing Metric Evaluator ---")
    
    # Initialize datasets and loaders
    gen_dataset = ImageFolderDataset(gen_dir, image_size=img_size)
    ref_dataset = ImageFolderDataset(ref_dir, image_size=img_size)
    
    assert len(gen_dataset) == len(ref_dataset), "Error: Directory file counts must match!"
    
    gen_loader = DataLoader(gen_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    ref_loader = DataLoader(ref_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Initialize Metrics
    # FID requires inputs to be converted to uint8 format [0, 255]
    fid_metric = FrechetInceptionDistance(feature=2048).to(device)
    kid_metric = KernelInceptionDistance(feature=2048, subset_size=min(batch_size, len(gen_dataset))).to(device)
    vgg_metric = VGGPerceptualLoss().to(device)
    
    cumulative_content, cumulative_style = 0.0, 0.0
    
    # Process Batches
    with torch.no_grad():
        for gen_imgs, ref_imgs in tqdm(zip(gen_loader, ref_loader), total=len(gen_loader), desc="Computing Metrics"):
            gen_imgs = gen_imgs.to(device)
            ref_imgs = ref_imgs.to(device)
            
            # Convert to uint8 format for distribution metrics
            gen_uint8 = (gen_imgs * 255).to(torch.uint8)
            ref_uint8 = (ref_imgs * 255).to(torch.uint8)
            
            # Update distribution manifolds
            fid_metric.update(ref_uint8, real=True)
            fid_metric.update(gen_uint8, real=False)
            
            kid_metric.update(ref_uint8, real=True)
            kid_metric.update(gen_uint8, real=False)
            
            # Update perceptual alignments
            c_dist, s_dist = vgg_metric(gen_imgs, ref_imgs)
            cumulative_content += c_dist.item() * gen_imgs.size(0)
            cumulative_style += s_dist.item() * gen_imgs.size(0)
            
    # Compute final metric benchmarks
    total_samples = len(gen_dataset)
    final_fid = fid_metric.compute().item()
    final_kid_mean, _ = kid_metric.compute()
    
    print("\n==========================================")
    print("         EVALUATION METRICS REPORT        ")
    print("==========================================")
    print(f" FID (Fréchet Inception Distance) : {final_fid:.4f}  (Lower is better)")
    print(f" KID (Kernel Inception Distance)  : {final_kid_mean.item():.4f}  (Lower is better)")
    print(f" Content Distance (VGG-19 Layer) : {cumulative_content / total_samples:.6f}")
    print(f" Style Distance (Gram Manifold)   : {cumulative_style / total_samples:.6f}")
    print("==========================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_dir", type=str, required=True, help="Path to your generated model outputs folder")
    parser.add_argument("--ref_dir", type=str, required=True, help="Path to real reference ground-truth images dataset")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=256)
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluate_directories(args.gen_dir, args.ref_dir, args.batch_size, args.img_size, device)