import queue,threading
class SpeechWorker:
 def __init__(self):self.q=queue.Queue();self.enabled=True;self.available=False;self.error=None;threading.Thread(target=self._run,daemon=True).start()
 def _run(self):
  try:import pyttsx3;engine=pyttsx3.init();self.available=True
  except Exception as e:self.error=str(e);self.enabled=False;print(f'Speech unavailable: {e}');return
  while True:
   text=self.q.get()
   if text is None:break
   try:engine.say(text);engine.runAndWait()
   except Exception as e:print(f'Speech error: {e}')
 def speak(self,text):
  if self.enabled and self.available:self.q.put(str(text));return True
  return False
 def close(self):self.q.put(None)
