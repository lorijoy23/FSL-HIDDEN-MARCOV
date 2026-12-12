"""Convert image/video folders to enhanced 129-D feature sequences."""
import os, glob, cv2, numpy as np
from enhanced_features import create_enhanced_hands_detector, preprocess_frame, extract_two_hand_feature, EMAFilter

IMAGE_EXTS={'.jpg','.jpeg','.png','.bmp'}
VIDEO_EXTS={'.mp4','.avi','.mov','.mkv'}


def process_video(path, hands):
    cap=cv2.VideoCapture(path); seq=[]; ema=EMAFilter(alpha=0.4)
    while True:
        ok,frame=cap.read()
        if not ok: break
        frame=preprocess_frame(frame)
        result=hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        feat=extract_two_hand_feature(result)
        if feat is not None: seq.append(ema.update(feat))
    cap.release()
    return np.asarray(seq,dtype=np.float32) if len(seq)>=2 else None


def process_image(path,hands):
    frame=cv2.imread(path)
    if frame is None: return None
    frame=preprocess_frame(frame)
    result=hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    feat=extract_two_hand_feature(result)
    if feat is None: return None
    # Static signs have no real temporal sequence. Repeat only for compatibility.
    return np.repeat(feat[None,:],15,axis=0).astype(np.float32)


def prepare_dataset(input_dir='dataset_raw',output_dir='dataset_enhanced'):
    if not os.path.isdir(input_dir): raise RuntimeError(f"Missing {input_dir}")
    os.makedirs(output_dir,exist_ok=True)
    hands=create_enhanced_hands_detector()
    try:
        for letter in sorted(os.listdir(input_dir)):
            inf=os.path.join(input_dir,letter)
            if not os.path.isdir(inf): continue
            outf=os.path.join(output_dir,letter.upper()); os.makedirs(outf,exist_ok=True)
            saved=0
            for path in sorted(glob.glob(os.path.join(inf,'*'))):
                ext=os.path.splitext(path)[1].lower()
                if ext in VIDEO_EXTS: seq=process_video(path,hands)
                elif ext in IMAGE_EXTS: seq=process_image(path,hands)
                else: continue
                if seq is not None and seq.shape[1]==129:
                    np.save(os.path.join(outf,f'sample_{saved}.npy'),seq); saved+=1
            print(f'[enhanced-prepare] {letter.upper()}: {saved} sequences')
    finally: hands.close()