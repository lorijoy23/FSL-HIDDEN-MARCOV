"""Webcam collector for genuine two-hand temporal sequences."""
import os,time,cv2,numpy as np
from enhanced_features import create_enhanced_hands_detector,draw_landmarks,preprocess_frame,extract_two_hand_feature,EMAFilter

def collect_for_letter(letter,dataset_dir='dataset_enhanced',n_samples=15,frames_per_sample=30,cam_index=0):
    out=os.path.join(dataset_dir,letter.upper()); os.makedirs(out,exist_ok=True)
    cap=cv2.VideoCapture(cam_index,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap=cv2.VideoCapture(cam_index)
    hands=create_enhanced_hands_detector(); count=len([x for x in os.listdir(out) if x.endswith('.npy')])
    recording=False; buffer=[]; ema=EMAFilter(alpha=.4)
    try:
        while count < n_samples:
            ok,frame=cap.read()
            if not ok: break
            frame=cv2.flip(frame,1); result=hands.process(cv2.cvtColor(preprocess_frame(frame),cv2.COLOR_BGR2RGB))
            if result.multi_hand_landmarks:
                for hand in result.multi_hand_landmarks: draw_landmarks(frame,hand)
                feat=extract_two_hand_feature(result)
                if feat is not None and recording: buffer.append(ema.update(feat))
            cv2.putText(frame,f'{letter.upper()} sample {count+1}/{n_samples} frames {len(buffer)}', (10,30),0,.7,(0,255,0),2)
            cv2.putText(frame,'SPACE=start/stop Q=quit',(10,60),0,.6,(255,255,255),1)
            cv2.imshow('Enhanced FSL Collector',frame); key=cv2.waitKey(1)&255
            if key==ord(' '):
                if not recording:
                    recording=True; buffer=[]; ema.reset()
                elif len(buffer)>=2:
                    np.save(os.path.join(out,f'sample_{count}_{int(time.time())}.npy'),np.asarray(buffer,dtype=np.float32)); count+=1; recording=False; buffer=[]; ema.reset()
            elif key==ord('q'): break
            if recording and len(buffer)>=frames_per_sample:
                np.save(os.path.join(out,f'sample_{count}_{int(time.time())}.npy'),np.asarray(buffer,dtype=np.float32)); count+=1; recording=False; buffer=[]; ema.reset()
    finally:
        cap.release(); hands.close(); cv2.destroyAllWindows()