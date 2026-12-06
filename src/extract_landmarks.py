import cv2
import numpy as np
SEQUENCE_FRAMES=12
FEATURES=126

def _hand_vector(result):
    out=np.zeros(FEATURES,dtype=np.float32)
    if not result or not result.hand_landmarks: return out
    for i,hand in enumerate(result.hand_landmarks[:2]):
        pts=np.array([[p.x,p.y,p.z] for p in hand],dtype=np.float32); pts-=pts[0]
        scale=np.linalg.norm(pts,axis=1).max()
        if scale>1e-6: pts/=scale
        out[i*63:(i+1)*63]=pts.flatten()
    return out

def extract_video(video_path,landmarker,n_frames=SEQUENCE_FRAMES):
    import mediapipe as mp
    cap=cv2.VideoCapture(str(video_path)); frames=[]
    try:
        total=max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),1); wanted=set(np.linspace(0,total-1,n_frames).astype(int).tolist()); idx=0
        while True:
            ok,bgr=cap.read()
            if not ok: break
            if idx in wanted:
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                result=landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)); frames.append(_hand_vector(result))
            idx+=1
    finally: cap.release()
    if not frames:return None
    arr=np.stack(frames)
    if len(arr)<n_frames: arr=np.concatenate([arr,np.zeros((n_frames-len(arr),FEATURES),np.float32)])
    return arr[:n_frames]
