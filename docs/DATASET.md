# Dataset Description

**Source:** RDD2022 (Road Damage Dataset 2022) — Czech Republic subset,
as uploaded by the user (`RDD2022_Czech.zip`).

- Official dataset home: https://github.com/sekilab/RoadDamageDetector
- Paper: Arya et al., "RDD2022: A multi-national image dataset for automatic
  Road Damage Detection", arXiv:2209.08538

## Folder layout (as uploaded)

```
Czech/
├── train/
│   ├── images/                 2,829 JPEGs, all 600x600
│   └── annotations/xmls/       2,829 Pascal-VOC XML files (1:1 with images)
└── test/
    └── images/                 709 JPEGs (NO annotations — official leaderboard test set)
```

## Classes present in this subset

| Code | Name | Instances (train) |
|---|---|---|
| D00 | Longitudinal Crack | 988 |
| D10 | Transverse Crack | 399 |
| D40 | Pothole | 197 |
| D20 | Alligator Crack | 161 |

(Full RDD2022 defines additional codes such as D01, D11, D43/D44, D50,
D0w0 for other countries; none of those appear in the Czech subset.)

## Key real statistics (from `preprocessing/01_data_understanding.py`)

- 1,745 total labeled damage instances across 2,829 images
- 1,757 images (62%) contain **no** damage (valid negative/background samples)
- Mean bounding box: ~93 x 62 px on a 600x600 image (small, distant-looking objects)
- 0 corrupted files, 0 exact duplicates, 0 missing image/annotation pairs

## Known limitation

Only the Czech subset was provided. Class balance is skewed toward cracks
(D00/D10) vs. potholes (D40) and alligator cracks (D20) — worth watching
for during training (consider class-weighted loss or oversampling if
recall on D20/D40 is poor).
