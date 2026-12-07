# Data format and feature preparation

## Labels and splits

`labels.csv` supports either the historical `ID,label` format (one WSI per case, ID equals filename stem), or `case_id,slide_id,label`. Use the latter if patient IDs and WSI filenames differ. Example (fictional identifiers):

```csv
case_id,slide_id,label
P001,SLIDE_001,0
P002,SLIDE_002,1
```

IDs are read as strings, including leading zeroes. Historical padded integer strings ending in `.0` are normalized; avoid such suffixes for genuine text IDs. Label values must be 0 or 1. Duplicated case IDs or slide IDs fail explicitly; the published cohort uses one slide per patient. Multi-slide patients require an independently specified patient-level aggregation protocol, which is not silently approximated here.

`splits_0.csv` (all rows are illustrative, not actual study IDs):

```csv
train,val,test
P001,P005,P007
P002,P006,P008
P003,,
P004,,
```

The split columns contain patient IDs, not slide IDs. The release requires each split to contain both classes; each patient must appear in exactly one split per iteration. With `--all_folds`, validation and test partitions must each cover the cohort exactly once and validation folds must be chosen from the same fixed test-fold partition. For the original study use the original 10 folds, not newly generated random splits.

## Morphology features and assignments

```text
local/SLIDE_001/features.csv
local/SLIDE_001/cluster_assignments.csv
```

The feature CSV has the `File_Path` column and 512 numeric columns in the original encoder feature order. The assignment CSV has `File_Path,Cluster` (local nonnegative integer ID). `File_Path` values must agree exactly between both files within a slide; path relocation is supported as long as both tables use the same strings. The file basename must encode coordinates. Preferred format is `x123_y456.png`. Legacy `123_456.png` and filenames with separate x/y tags are accepted; confirm parsing matches the H5 coordinates. Never infer coordinates from row order. Duplicate, unmatched or non-finite values fail instead of being silently discarded. For the original local results in nested `features/<slide_id>/` folders, `--cluster_root` may point to the parent directory; the pipeline searches recursively and rejects duplicate slide directories. The morphology feature CSV should be named `features.csv` (a unique compatible historical CSV is accepted).

## Prediction H5 files

`prediction/SLIDE_001.h5` contains `features` (float `[N,1536]`) and `coords` (integer `[N,2]`, x/y at level 0). Coordinates need not be sorted in the same order as the morphology CSV, but the sets must match exactly. Keys are always `(slide_id,x,y)`; equal coordinates in different slides are independent. Use the same patch set in both encoders. If the original pipelines filtered different tiles, reconcile the extraction manifests first rather than dropping mismatches during training.

## Encoder adapter (optional)

The original framework, now integrated in `TCAMIL/Cluster/`, references missing `Encoders/AECRCEncoder.py`, `Encoders/UNI2Encoder.py` and other modules. No original AE_CRC/UNI2-h encoder implementation, checkpoint or original preprocessing configuration was supplied. The release therefore starts from pre-extracted features and provides a controlled adapter; it does not claim that a new encoder is equivalent to the original.

To extract features, either export your exact frozen encoder to TorchScript with output `[B,D]`, or expose a trusted Python function as `--encoder_factory your_module:load_encoder` receiving the checkpoint path and returning `torch.nn.Module`. Your factory is responsible for instantiating the original architecture, loading weights strictly, and producing the correct pooled output. The official AE_CRC source link in the upstream README is https://github.com/rathinaraja/AutoEncoder_Image_Reconstruction. UNI2-h must be obtained under its applicable terms. The `--mean`, `--std`, `--image_size` and `--interpolation` flags are mandatory: supply the original RGB preprocessing, not arbitrary defaults.

Example command syntax (replace the mean/std values with the actual encoder configuration; values below are shell variables, not inferred parameters):

```bash
python -m TCAMIL.Cluster.extract_features \
  --patch_root data/gansu/tiles \
  --output_root data/gansu/morphology \
  --encoder weights/ae_crc_encoder.ts \
  --kind morphology --feature_dim 512 --image_size 256 \
  --mean $AE_MEAN_R $AE_MEAN_G $AE_MEAN_B \
  --std $AE_STD_R $AE_STD_G $AE_STD_B \
  --interpolation "$AE_INTERPOLATION"

python -m TCAMIL.Cluster.extract_features \
  --patch_root data/gansu/tiles \
  --output_root data/gansu/prediction \
  --encoder weights/uni2h_encoder.ts \
  --kind prediction --feature_dim 1536 --image_size 224 \
  --mean $UNI_MEAN_R $UNI_MEAN_G $UNI_MEAN_B \
  --std $UNI_STD_R $UNI_STD_G $UNI_STD_B \
  --interpolation "$UNI_INTERPOLATION"
```

Each tile directory corresponds to a slide ID. The adapter records encoder hashes and preprocessing settings. It rejects missing tiles, unreadable images, incompatible output dimensions and duplicate coordinates. It intentionally does not download weights, reconstruct a missing architecture from a guessed design, or replace the original tiling/tissue-mask implementation. Only load trusted TorchScript models and factories. Preserve original pre-extracted features for exact legacy comparisons.
