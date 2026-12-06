"""SignSpeak OpenCV desktop app. Press q to quit, s to speak last prediction."""
from pathlib import Path
from collections import deque
import cv2
from src.predictor import SignPredictor
from src.speech import SpeechWorker

ROOT = Path(__file__).parent

def main():
    predictor = SignPredictor(ROOT / "models" / "signs.joblib")
    speech = SpeechWorker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera unavailable. Check permissions or edit camera index in config.yaml.")
        speech.close()
        return
    print("SignSpeak | q: quit | s: speak | p: speech | [ ]: lower/raise confidence | demo keys 1-3")
    latest = None
    demo_label = None
    last_spoken = None
    history = deque(maxlen=5)
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            label, confidence, annotated = predictor.predict_frame(frame)
            # Keep model coordinates in the same orientation as training videos;
            # mirror only the displayed preview for a natural self-view.
            annotated = cv2.flip(annotated, 1)
            if label:
                latest = label
                if not history or history[-1] != label: history.append(label)
                if speech.enabled and label != last_spoken and speech.speak(label):
                    last_spoken = label
                cv2.putText(annotated, f"{label}  {confidence:.0%}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (30,220,60), 2)
            else:
                if predictor.ready and not predictor.hands_present: last_spoken = None
                if not predictor.ready and demo_label:
                    cv2.putText(annotated, f"DEMO MODE (selected example): {demo_label}", (20,45), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,180,255), 2)
                else:
                    msg = "DEMO MODE - select example 1-3" if not predictor.ready else predictor.status
                    cv2.putText(annotated, msg, (20,45), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,180,255), 2)
            if history:
                cv2.putText(annotated, "Recent: " + " | ".join(history), (20, annotated.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
            status = ("Speech unavailable" if speech.error else
                      "Speech starting..." if not speech.available else
                      "Speech ON (p toggles)" if speech.enabled else "Speech OFF (p toggles)")
            cv2.putText(annotated, status, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, .55, (220,220,220), 1)
            cv2.imshow("SignSpeak - ISL word prototype", annotated)
            key = cv2.waitKey(1) & 0xff
            if key == ord('q'): break
            if not predictor.ready and key in (ord('1'), ord('2'), ord('3')):
                demo_label = {ord('1'): 'HELLO (example)', ord('2'): 'THANK YOU (example)', ord('3'): 'HELP (example)'}[key]
                latest = demo_label
                if not history or history[-1] != demo_label: history.append(demo_label)
                if speech.enabled and demo_label != last_spoken and speech.speak(demo_label):
                    last_spoken = demo_label
            if key == ord('p'):
                if speech.available:
                    speech.enabled = not speech.enabled
                    print(f"Speech {'enabled' if speech.enabled else 'disabled'}")
                else: print(f"Speech unavailable: {speech.error or 'engine is still starting'}")
            if key == ord('['):
                predictor.threshold=max(0.02,round(predictor.threshold-.02,2))
                print(f"Confidence threshold: {predictor.threshold:.2f}")
            if key == ord(']'):
                predictor.threshold=min(.95,round(predictor.threshold+.02,2))
                print(f"Confidence threshold: {predictor.threshold:.2f}")
            if key == ord('s') and latest and not speech.speak(latest):
                print(f"Speech unavailable: {speech.error or 'engine is still starting'}")
    finally:
        cap.release(); cv2.destroyAllWindows(); speech.close()

if __name__ == "__main__": main()
