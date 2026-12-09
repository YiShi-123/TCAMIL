# Standard library imports
import os
import csv
import importlib
import numpy as np
from tqdm import tqdm
from pathlib import Path 
from PIL import Image

# PyTorch imports
import torch
from torch.utils.data import Dataset, DataLoader 
from torchvision import transforms 

# Custom imports  
from Config import Config 

#To avoid ValueError: Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK
os.environ['PIL_MAX_TEXT_CHUNK'] = '10485760'  # 100MB
from PIL import PngImagePlugin
PngImagePlugin.MAX_TEXT_CHUNK = 10 * 1024 * 1024  # 100MB

# Import only the selected encoder. AE-CRC is supplied; other adapters are optional.
Available_Encoders = { 
    'ae_crc': ('AECRCEncoder', 'AECRCEncoder'),
    'resnet50': ('ResNet50Encoder', 'ResNet50Encoder'),
    'resnet50_1024': ('ResNet50_1024Encoder', 'ResNet50_1024Encoder'),
    'resnet18': ('ResNet18Encoder', 'ResNet18Encoder'),
    'densenet121': ('DenseNet121Encoder', 'DenseNet121Encoder'),
    'efficientnet_b0': ('EfficientNetB0Encoder', 'EfficientNetB0Encoder'),
    'efficientnet_b7': ('EfficientNetB7Encoder', 'EfficientNetB7Encoder'),
    'vit_b16': ('ViTEncoder', 'ViTEncoder'),
    'custom_cnn': ('CustomCNNEncoder', 'CustomCNNEncoder'),
    'uni': ('UNIEncoder', 'UNIEncoder'),
    'conch': ('CONCHEncoder', 'CONCHEncoder'),
    'prov_gigapath': ('ProvGigaPathEncoder', 'ProvGigaPathEncoder'),
    'ctranspath': ('CTransPathEncoder', 'CTransPathEncoder'),
    'uni_v2': ('UNI2Encoder', 'UNI2Encoder'),
    'dinov2': ('dinov2_extractor', 'DinoV2Extractor'),
}

# Encoder factory for easy instantiation
class TileDataset(Dataset):
    """Dataset class for loading tiles from folders with robust error handling"""
    
    def __init__(self, folder_path, transform=None, sub_folders=None):
        self.folder_path = Path(folder_path)
        self.image_files = []
        self.transform = transform or transforms.ToTensor()
        self.sub_folders = sub_folders
        self.image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']        
        self._collect_image_files()
    
    def _collect_image_files(self):
        """Collect all valid image files from the folder structure"""
        if not self.folder_path.exists():
            print(f"Warning: Folder path does not exist: {self.folder_path}")
            return
            
        for root, dirs, files in os.walk(self.folder_path):
            root_path = Path(root)
            if self.sub_folders:
                selected = [self.folder_path / name.strip() for name in self.sub_folders.split(',')]
                if not any(root_path.is_relative_to(path) or path.is_relative_to(root_path) for path in selected):
                    dirs[:] = []
                    continue
                if not any(root_path.is_relative_to(path) for path in selected):
                    files = []
            for file_name in files:
                if any(file_name.lower().endswith(ext) for ext in self.image_extensions):
                    img_path = root_path / file_name
                    class_label = root_path.relative_to(self.folder_path)
                    if str(class_label) == '.':
                        class_label = self.folder_path.name
                    self.image_files.append((str(img_path), str(class_label))) 
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path, class_label = self.image_files[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except (OSError, IOError, Exception) as e:
            print(f"[WARNING] Skipping unreadable image: {img_path}: {e}")
            return None
        
        # Apply transformations
        if self.transform:
            img = self.transform(img)
            
        return img, class_label, img_path 
        
# Loading encoder
def get_encoder_class(encoder_name):
    """Factory function to create encoder instances"""
    if encoder_name.lower() not in Available_Encoders:
        available = ', '.join(Available_Encoders.keys())
        raise ValueError(f"Unknown encoder '{encoder_name}'. Available encoders: {available}")
    
    module_name, class_name = Available_Encoders[encoder_name.lower()]
    try:
        module = importlib.import_module(f"Encoders.{module_name}")
    except ModuleNotFoundError as exc:
        if exc.name in {"Encoders", f"Encoders.{module_name}"}:
            raise ModuleNotFoundError(
                f"Encoder '{encoder_name}' needs Encoders/{module_name}.py. "
                "Only the AE-CRC adapter is bundled; restore the original adapter "
                "and its dependencies to use another encoder."
            ) from exc
        raise
    return getattr(module, class_name)


def custom_collate_fn(batch):
    """Custom collate function to filter out None values from corrupted images"""
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None, None, None
    return torch.stack([item[0] for item in batch]), \
           [item[1] for item in batch], \
           [item[2] for item in batch]

    
# Feature extraction using encoder from AutoEncoder
def extract_features(input_folder_path: str, folder_name: str, n_samples: int, config: Config, device: torch.device, actual_gpu_id=None):
    
    # Get GPU information for display
    device_display = f"GPU:{actual_gpu_id}" if actual_gpu_id is not None else str(device)
    encoder_name = config.feature_extractor

    # Create encoder with proper device handling
    encoder_class = get_encoder_class(encoder_name) 
    encoder = encoder_class(config, actual_gpu_id)
    feature_dim = encoder.feature_dim
    
    dataset = TileDataset(folder_path=input_folder_path, transform=encoder.transform,
                          sub_folders=config.sub_folders)
 
    if len(dataset) == 0:
        print(f"No images found in {input_folder_path}. Skipping.")
        return None, 0

    # Optimized DataLoader settings
    num_workers = 4 if encoder.device.type == 'cuda' else 2
    if getattr(config, 'num_workers', None) is not None:
        num_workers = config.num_workers
    
    data_loader = DataLoader(dataset = dataset, batch_size = config.batch_size, shuffle = False, num_workers = num_workers,
        pin_memory = True if encoder.device.type == 'cuda' else False, persistent_workers = True if num_workers > 0 else False,
        prefetch_factor = 4 if num_workers > 0 else None, collate_fn=custom_collate_fn)
    
    # Create temporary feature directory
    temp_feature_dir = os.path.join(config.output_path, 'temp_features', folder_name)
    os.makedirs(temp_feature_dir, exist_ok=True)
    
    # Determine where to save features
    if config.store_features:
        folder_feature_dir = os.path.join(config.feature_dir, folder_name)
        os.makedirs(folder_feature_dir, exist_ok=True)
        feature_file = os.path.join(folder_feature_dir, "features.csv")
    else:
        feature_file = os.path.join(temp_feature_dir, "features.csv")
    
    progress_desc = f"|{folder_name}| - |{device_display}| - |Features Extraction|"
    
    written_samples = 0
    with open(feature_file, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        header = [f"Feature_{i}" for i in range(1, feature_dim + 1)] + ["File_Path"]
        writer.writerow(header)
        
        # Model is already on encoder.device, don't move it again
        encoder.model.eval()
        
        with torch.no_grad():
            progress_bar = tqdm(data_loader, desc = progress_desc, unit = "batch", leave = True, ncols = 120,
                bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
            
            for batch_idx, (images, labels, paths) in enumerate(progress_bar):
                try:
                    # Skip if batch is None (from collate function)
                    if images is None:
                        continue
                    
                    valid_mask = images.sum(dim=[1, 2, 3]) != 0
                    valid_images = images[valid_mask]
                    valid_paths = [p for p, m in zip(paths, valid_mask) if m]
                    
                    # Skip empty batches
                    if len(valid_images) == 0:
                        continue
                    
                    batch = valid_images.to(encoder.device, non_blocking=True)
                    
                    # Extract features
                    features = encoder.extract_features(batch)
                    
                    # Features are already numpy array, no need to call .cpu()
                    latent_cpu = np.asarray(features)
                    if latent_cpu.shape != (len(valid_paths), feature_dim) or not np.isfinite(latent_cpu).all():
                        raise ValueError(
                            f"Expected finite features of shape {(len(valid_paths), feature_dim)}, "
                            f"got {latent_cpu.shape}"
                        )
                    
                    # Batch write to CSV
                    rows = [list(feature_vector) + [path] for feature_vector, path in zip(latent_cpu, valid_paths)]
                    writer.writerows(rows)
                    written_samples += len(rows)
                    
                    # Update progress less frequently
                    if batch_idx % 10 == 0:
                        processed_samples = (batch_idx + 1) * config.batch_size
                        if encoder.device.type == 'cuda':
                            memory_info = f'{torch.cuda.memory_allocated(encoder.device) // 1024**2}MB'
                        else:
                            memory_info = 'N/A'
                        progress_bar.set_postfix({
                            'Samples': f'{min(processed_samples, len(dataset))}/{len(dataset)}',
                            'Memory': memory_info
                        })
                    
                    # Clear cache less frequently
                    if batch_idx % 100 == 0 and encoder.device.type == 'cuda':
                        torch.cuda.empty_cache()
                        
                except Exception as e:
                    raise RuntimeError(
                        f"Feature extraction failed at batch {batch_idx} in {folder_name}: {e}"
                    ) from e
       
    if written_samples == 0:
        raise ValueError(f"No valid features were extracted for WSI {folder_name}.")
    print(f"[{folder_name}] Wrote {written_samples}/{len(dataset)} patch features.")
    return feature_file, written_samples, temp_feature_dir
