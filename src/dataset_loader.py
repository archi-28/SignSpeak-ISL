from pathlib import Path
import pandas as pd
import re
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}

def friendly_label(folder_name):
    """Turn Amrita's numbered directory labels into readable output labels."""
    raw = folder_name.split(".", 1)[-1]
    aliases = {"youareperfect": "you are perfect", "goodmorning": "good morning",
               "thankyou": "thank you", "tommorow": "tomorrow",
               "umberlla": "umbrella"}
    return aliases.get(raw.lower(), raw.replace("_", " ").replace("-", " ").lower())

def source_group(video_path):
    """Approximate recording source from Amrita's signer-prefixed filenames."""
    stem=Path(video_path).stem.lower()
    known=("krishnaraj","manideep","nachiketh","sohit","bhanu","tejeswara","suraneni","rashmi","heera","karunya")
    for name in known:
        if stem.startswith(name): return name
    if re.match(r"^0403(?:\(|$)",stem): return "0403"
    return "generic"

def load_class_folders(dataset_root):
    """Read folder-per-class videos such as the Amrita SLR archive."""
    root = Path(dataset_root)
    rows = []
    for video in sorted(root.rglob("*")):
        if video.is_file() and video.suffix.lower() in VIDEO_SUFFIXES:
            # Amrita archives may have a common top-level 'sign project' folder.
            label_dir = video.parent
            rows.append({"label": friendly_label(label_dir.name), "video": str(video), "group": source_group(video)})
    if not rows:
        raise ValueError(f"No videos found beneath {root}")
    return rows

def load_include_metadata(csv_path, include50=True):
    df = pd.read_csv(csv_path)
    required = {"label", "video_path"}
    if not required.issubset(df.columns): raise ValueError(f"Expected {sorted(required)}; found {list(df.columns)}")
    if include50 and "include_50" in df: df = df[df["include_50"].astype(str).str.lower().isin(["true", "1"])]
    return df.reset_index(drop=True)

def resolve_video(root, video_path):
    p=Path(str(video_path))
    return p if p.is_absolute() and p.exists() else Path(root)/p

def validate_rows(df, video_root):
    rows=[]
    for _,row in df.iterrows():
        p=resolve_video(video_root,row.video_path)
        if p.is_file(): rows.append({"label":str(row.label),"video":str(p)})
    return rows
