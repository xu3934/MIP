import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os
from glob import glob

# 預測結果路徑
pred_dir = glob(os.path.expanduser("~/EMCAD/model_pth/**/predictions/**/*_pred.nii.gz"), recursive=True)
img_dir = glob(os.path.expanduser("~/EMCAD/model_pth/**/predictions/**/*_img.nii.gz"), recursive=True)
gt_dir = glob(os.path.expanduser("~/EMCAD/model_pth/**/predictions/**/*_gt.nii.gz"), recursive=True)

# 輸出資料夾
output_dir = os.path.expanduser("~/EMCAD/visualizations")
os.makedirs(output_dir, exist_ok=True)

# 器官顏色對應
colors = {
    0: [0, 0, 0],        # 背景
    1: [255, 0, 0],      # spleen (脾臟) - 紅
    2: [0, 255, 0],      # right kidney (右腎) - 綠
    3: [0, 0, 255],      # left kidney (左腎) - 藍
    4: [255, 255, 0],    # gallbladder (膽囊) - 黃
    5: [255, 0, 255],    # pancreas (胰臟) - 紫
    6: [0, 255, 255],    # liver (肝臟) - 青
    7: [255, 128, 0],    # stomach (胃) - 橙
    8: [128, 0, 255],    # aorta (主動脈) - 紫藍
}

def mask_to_rgb(mask):
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for label, color in colors.items():
        rgb[mask == label] = color
    return rgb

# 取得所有 case
cases = set()
for f in pred_dir:
    case = os.path.basename(f).replace('_pred.nii.gz', '')
    cases.add(case)

print(f"Found {len(cases)} cases: {sorted(cases)}")

for case in sorted(cases):
    pred_file = [f for f in pred_dir if case in f][0]
    img_files = [f for f in img_dir if case in f]
    gt_files = [f for f in gt_dir if case in f]
    
    pred = nib.load(pred_file).get_fdata()
    img = nib.load(img_files[0]).get_fdata() if img_files else None
    gt = nib.load(gt_files[0]).get_fdata() if gt_files else None
    
    n_slices = pred.shape[2]
    slice_indices = [n_slices // 4, n_slices // 2, 3 * n_slices // 4]
    
    for idx in slice_indices:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        if img is not None:
            axes[0].imshow(img[:, :, idx], cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        if gt is not None:
            axes[1].imshow(mask_to_rgb(gt[:, :, idx].astype(int)))
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')
        
        axes[2].imshow(mask_to_rgb(pred[:, :, idx].astype(int)))
        axes[2].set_title('Prediction')
        axes[2].axis('off')
        
        plt.suptitle(f'{case} - Slice {idx}')
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f'{case}_slice{idx}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

print(f"\nAll visualizations saved to: {output_dir}")
