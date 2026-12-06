# Dataset setup

The Amrita SLR dataset ZIP supplied by the user has been extracted under `data/raw/amrita/`. It contains 978 video files in 49 class folders (the archive's numbered labels skip a class number); the directory name is treated as the label. The compressed download was about 1.47 GB and extracted contents are about 1.49 GB. The public dataset page describes 50 signs and CC BY 4.0, but this particular archive's observed folder listing has 49 classes. Check the folder list and cite the dataset in any presentation.

The official MediaPipe Hand Landmarker task asset is saved at `models/hand_landmarker.task`. Raw videos and derived feature arrays are ignored by Git.

INCLUDE remains supported through metadata CSV (`label`, `video_path`, optional `include_50`) and separately downloaded local videos; it is not bundled here.
