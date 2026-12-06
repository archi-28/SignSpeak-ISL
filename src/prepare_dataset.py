import argparse
from pathlib import Path
import json,numpy as np
from collections import defaultdict
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from src.dataset_loader import load_include_metadata,validate_rows,load_class_folders
from src.extract_landmarks import extract_video

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--metadata'); ap.add_argument('--video-root'); ap.add_argument('--dataset-root'); ap.add_argument('--task-model',default='models/hand_landmarker.task'); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--per-class-limit',type=int,default=8); ap.add_argument('--out',default='data/processed'); a=ap.parse_args()
    if a.dataset_root:
        rows=load_class_folders(a.dataset_root)
    elif a.metadata and a.video_root:
        rows=validate_rows(load_include_metadata(a.metadata),a.video_root)
    else:
        ap.error('Provide --dataset-root for class-folder datasets, or both --metadata and --video-root for INCLUDE.')
    if a.per_class_limit > 0:
        by_label=defaultdict(lambda:defaultdict(list))
        for row in rows:
            group=row.get('group') or row['label']
            by_label[row['label']][group].append(row)
        balanced=[]
        for label in sorted(by_label):
            groups=by_label[label]
            while len([r for r in balanced if r['label']==label]) < a.per_class_limit:
                advanced=False
                for group in sorted(groups):
                    if groups[group] and len([r for r in balanced if r['label']==label]) < a.per_class_limit:
                        balanced.append(groups[group].pop(0)); advanced=True
                if not advanced: break
        rows=balanced
    if a.limit: rows=rows[:a.limit]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); opts=vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=a.task_model),num_hands=2)
    X=[];y=[];paths=[]
    with vision.HandLandmarker.create_from_options(opts) as detector:
        for i,r in enumerate(rows):
            seq=extract_video(r['video'],detector)
            if seq is not None:X.append(seq);y.append(r['label']);paths.append(r['video'])
            if (i+1)%20==0:print(f'{i+1}/{len(rows)}')
    if not X:raise SystemExit('No readable videos; verify extracted paths.')
    np.savez_compressed(out/'sign_sequences.npz',X=np.stack(X),y=np.array(y),paths=np.array(paths)); (out/'README.json').write_text(json.dumps({'samples':len(X),'classes':sorted(set(y)),'frames':12,'features':126,'videos_per_class_limit':a.per_class_limit,'selection':'deterministic round-robin across filename source groups'},indent=2));print(f'Saved {len(X)} sequences')
if __name__=='__main__':main()
