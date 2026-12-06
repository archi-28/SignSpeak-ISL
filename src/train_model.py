import argparse,json
from pathlib import Path
import numpy as np,joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report,accuracy_score

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data/processed/sign_sequences.npz');ap.add_argument('--out',default='models/signs.joblib');a=ap.parse_args()
    z=np.load(a.data,allow_pickle=False); X=z['X'].reshape(len(z['X']),-1);y=z['y'].astype(str);labels,counts=np.unique(y,return_counts=True)
    if len(labels)<2 or counts.min()<2:raise SystemExit('Need two or more videos per class and at least two classes.')
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=ExtraTreesClassifier(n_estimators=300,class_weight='balanced',max_features='sqrt',random_state=42,n_jobs=-1);model.fit(Xtr,ytr);pred=model.predict(Xte)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);joblib.dump({'model':model,'frames':12,'features':126,'classifier':'ExtraTrees'},a.out)
    metrics={'accuracy':accuracy_score(yte,pred),'classification_report':classification_report(yte,pred,output_dict=True,zero_division=0),'split':'random stratified video-level 80/20; signer metadata unavailable'}
    Path('models/metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps({'accuracy':metrics['accuracy'],'classes':len(labels)},indent=2))
if __name__=='__main__':main()
