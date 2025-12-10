# EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation

這是 CVPR 2024 論文 EMCAD 的復現結果。

## 環境需求

- Python 3.8
- CUDA 11.3+
- GPU: NVIDIA RTX 3090 / A6000 或同等級

## 安裝步驟

### 1. 建立 Conda 環境
```bash
conda create -n emcadenv python=3.8
conda activate emcadenv
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html
pip install -r requirements.txt
```

### 2. 資料集準備

**Synapse Multi-organ Dataset:**
- 下載預處理資料：https://drive.google.com/file/d/1tGqMx-E4QZpSg2HQbVq5W3KSTHSG0hjK/view
- 解壓縮到 `./data/synapse/`
- 確保結構如下：
```
data/synapse/
├── train_npz/
├── test_vol_h5/
└── lists/
```

**ACDC Dataset:**
- 下載：https://drive.google.com/file/d/13qYHNIWTIBzwyFgScORL2RFd002vrPF2/view
- 解壓縮到 `./data/ACDC/`

### 3. 預訓練權重

下載 PVTv2-B2 權重：
- https://drive.google.com/drive/folders/1Eu8v9vMRvt-dyCH0XSV2i77lAd62nPXV
- 放到 `./pretrained_pth/pvt/pvt_v2_b2.pth`

## 訓練

### Synapse 資料集
```bash
CUDA_VISIBLE_DEVICES=0 python -W ignore train_synapse.py \
    --root_path ./data/synapse/train_npz \
    --volume_path ./data/synapse/test_vol_h5 \
    --encoder pvt_v2_b2
```

訓練參數：
- Epochs: 300
- Batch size: 6
- Learning rate: 0.0001
- Image size: 224x224

訓練時間約 70-80 小時（RTX A6000）

## 測試
```bash
python test_synapse.py \
    --volume_path ./data/synapse/test_vol_h5 \
    --encoder pvt_v2_b2 \
    --max_iterations 50000 \
    --seed 2222 \
    --is_savenii
```

## 復現結果

| 器官 | Dice Score |
|------|------------|
| Spleen (脾臟) | 90.8% |
| Right Kidney (右腎) | 83.1% |
| Left Kidney (左腎) | 87.8% |
| Gallbladder (膽囊) | 71.0% |
| Pancreas (胰臟) | 66.8% |
| Liver (肝臟) | 95.4% |
| Stomach (胃) | 82.5% |
| Aorta (主動脈) | 88.5% |
| **平均** | **83.24%** |

## 視覺化

執行視覺化腳本：
```bash
python visualize.py
```

結果會儲存在 `./visualizations/` 資料夾

## 檔案結構
```
EMCAD/
├── data/
│   ├── synapse/
│   │   ├── train_npz/
│   │   ├── test_vol_h5/
│   │   └── lists/
│   └── ACDC/
├── pretrained_pth/
│   └── pvt/
│       └── pvt_v2_b2.pth
├── model_pth/                    # 訓練好的模型
├── visualizations/               # 視覺化結果
├── train_synapse.py
├── test_synapse.py
├── visualize.py
└── README_REPRODUCTION.md
```

## 引用
```bibtex
@inproceedings{rahman2024emcad,
  title={Emcad: Efficient multi-scale convolutional attention decoding for medical image segmentation},
  author={Rahman, Md Mostafijur and Munir, Mustafa and Marculescu, Radu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={11769--11779},
  year={2024}
}
```

## 參考

- 原始論文：https://arxiv.org/abs/2405.06880
- 官方 GitHub：https://github.com/SLDGroup/EMCAD
