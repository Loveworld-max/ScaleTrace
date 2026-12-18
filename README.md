# ScaleTrace

Cross-domain anomaly localization with coverage normalization and signed scale residuals.

ScaleTrace maps four overlapping crops back to the full image and divides each pixel by its coverage. A signed residual decoder learns how crop responses differ from the full image. Response-guided image scoring (RGIS) combines local evidence with a global classification token.

## Installation

Run from the repository root. The environment pins the packages used for CPU checks. For training use a CUDA device with BF16 support and a compatible PyTorch build.

~~~bash
conda env create -f environment.yml
conda activate scaletrace
python smoke.py
python setup_visualad.py
~~~

Alternatively use Python 3.13, Git and pip install -r requirements.txt. The smoke test uses synthetic tensors and needs no datasets or weights. The setup script retrieves only two Python modules from [VisualAD](https://github.com/7HHHHH/VisualAD/tree/ba7a866e62eebeeda52a9f85f4d8388f691042d8/utils) into the ignored utils directory. Their original terms apply.

Obtain the original ViT-L/14@336px TorchScript checkpoint from [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py) and save it as ViT-L-14-336px.pt. Use trusted weights only. Expected SHA-256 is 3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02.

## Data

Obtain MVTec AD, VisA or BTAD from the respective providers. Create one CSV per split. Paths are relative to the CSV. Use an empty mask for normal images and a grayscale mask with foreground 255 for anomalies. Image labels come from resized masks. Each validation category needs both labels.

~~~csv
image,mask,category
images/normal.png,,candle
images/defect.png,masks/defect.png,candle
~~~

Keep held-out and target examples out of fitting. Use one target category per evaluation CSV and average category metrics equally. Train on MVTec AD for VisA, or on VisA for MVTec AD and BTAD.

## Train and evaluate

~~~bash
python run.py train data/train.csv runs/model.pt --source mvtec --seed 111 --clip ViT-L-14-336px.pt
python run.py eval data/candle.csv runs/model.pt --source mvtec --clip ViT-L-14-336px.pt
python run.py eval data/candle.csv runs/model.pt --source mvtec --clip ViT-L-14-336px.pt --base-only
python run.py eval data/candle.csv runs/model.pt --source mvtec --clip ViT-L-14-336px.pt --rgis data/train.csv data/valid.csv
~~~

Training saves epoch six after two three-epoch cosine schedules. Use distinct checkpoint paths for seeds 111, 222 and 333. The source argument always specifies the training domain. Evaluation smooths maps with Gaussian sigma 4. Default image AP uses the strongest 1% of the smoothed map. The base-only option bypasses decoding on the same jointly trained model. RGIS fits a classifier on source training tokens and a ranking gate on source validation examples. It reports image AUROC, AP and F1-max in percent and recomputes source features on each invocation.

## Implementation and verification

| File | Purpose |
| --- | --- |
| public_trunk.py | Frozen CLIP vision blocks |
| network.py | Five views, feature adapters and coverage-normalized fusion |
| ssid_decoder.py | Signed residual decoder and segmentation loss |
| rgis.py | Spatial statistics, classifier selection and ranking gate |
| run.py | Portable CSV training and evaluation interface |

This release adapts the industrial experiment scripts to a CSV interface. The original split manifests, trained weights, medical evaluation pipeline and full ablation suite are outside this release. Exact paper metrics depend on the original splits and environment.

CPU checks covered coverage normalization, decoder gradients, RGIS target-label independence and a single training update with public CLIP weights followed by checkpoint reload and evaluation on synthetic images. Full benchmark training and CUDA execution have not been verified with this interface.
