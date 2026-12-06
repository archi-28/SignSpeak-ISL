from collections import Counter,deque
from pathlib import Path
import cv2,numpy as np,joblib

class SignPredictor:
 def __init__(self,model_path,threshold=.20):
  self.ready=False;self.threshold=threshold;self.history=deque(maxlen=36);self.predictions=deque(maxlen=5);self.detector=None;self.hands_present=False;self.status='Model unavailable';self.candidate=None;self.score=0.
  if Path(model_path).exists():
   import mediapipe as mp
   from mediapipe.tasks import python
   from mediapipe.tasks.python import vision
   self.model=joblib.load(model_path)['model'];self.ready=True;self.status='Model loaded';task=Path('models/hand_landmarker.task')
   if task.exists():self.detector=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(task)),num_hands=2))
 def predict_frame(self,frame):
  if not self.ready or self.detector is None:self.status='Model or hand landmark model unavailable';return None,0.,frame
  import mediapipe as mp
  from src.extract_landmarks import _hand_vector,SEQUENCE_FRAMES
  result=self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)));hands=getattr(result,'hand_landmarks',[]);annotated=frame.copy()
  for hand in hands:
   for p in hand:cv2.circle(annotated,(int(p.x*frame.shape[1]),int(p.y*frame.shape[0])),3,(40,220,90),-1)
  self.hands_present=bool(hands)
  if not hands:self.history.clear();self.predictions.clear();self.candidate=None;self.score=0.;self.status='No hands detected — move both hands into view';return None,0.,annotated
  self.history.append(_hand_vector(result));seq=list(self.history)[::3]
  if len(self.history)<36:self.status=f'Hand detected — hold sign steady ({len(self.history)}/36 frames)';return None,0.,annotated
  seq=seq[-SEQUENCE_FRAMES:]
  if len(seq)<SEQUENCE_FRAMES:seq=[np.zeros(126,np.float32)]*(SEQUENCE_FRAMES-len(seq))+seq
  sample=np.array(seq).reshape(1,-1)
  if hasattr(self.model,'predict_proba'):
   values=np.asarray(self.model.predict_proba(sample))[0];idx=int(values.argmax());label=str(self.model.classes_[idx]);score=float(values[idx])
  else:
   label=str(self.model.predict(sample)[0]);scores=np.asarray(self.model.decision_function(sample))[0]
   weights=np.exp(scores-scores.max());relative=weights/weights.sum()
   idx=int(np.flatnonzero(self.model.classes_==label)[0]);score=float(relative[idx])
  self.candidate=label;self.score=score
  self.predictions.append((label,score) if score>=self.threshold else (None,score))
  accepted=[item[0] for item in self.predictions if item[0] is not None]
  if not accepted:self.status=f'Low score — candidate {label} ({score:.2f}; threshold {self.threshold:.2f})';return None,score,annotated
  stable,count=Counter(accepted).most_common(1)[0]
  if count<3:self.status=f'Stabilizing — {stable} ({count}/3 matching predictions)';return None,score,annotated
  stable_scores=[value for candidate,value in self.predictions if candidate==stable]
  self.status=f'Recognized: {stable}'
  return stable,float(np.mean(stable_scores)),annotated
