"""Responsive dual FSL comparison: independent latest-frame workers, no inference/UI blocking.
Replace comparison_recognizer.py with this file. Uses existing trained models unchanged.
"""
import argparse
import csv
import os
import threading
import time
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np

from recognizer import load_models as load_original, WINDOW_SIZE as OW
from enhanced_recognizer import (
    load_models as load_enhanced, load_confidence_temperature, score_confidence,
    WINDOW_SIZE as EW, MIN_SEQUENCE_LENGTH, SMOOTHING_WINDOW, STABLE_REQUIRED,
    RELEASE_FRAMES_REQUIRED, TEMPORAL_ALPHA, REJECTION_ENABLED,
    THRESHOLDS_ARE_RAW, THRESHOLD_REFERENCE_WEIGHT, EMA_ALPHA,
)
from utils import create_hands_detector, extract_feature
from enhanced_features import (
    create_enhanced_hands_detector, extract_two_hand_feature, EMAFilter,
    draw_landmarks as draw_enhanced_landmarks,
)

WINDOW_NAME = "FSL | Existing HMM vs Enhanced GMM-HMM"
ORIGINAL_STABILITY_FRAMES = 8
ORIGINAL_CONFIDENCE_COMMIT = .15
DEFAULT_EXISTING_DELAY = 0.0  # no artificial baseline delay; optional via CLI
DEFAULT_EXISTING_TEMPERATURE = 3.0  # softens relative scores; not calibration
ADAPTIVE_MIN_STREAK = 2
ADAPTIVE_MAX_STREAK = 4
ADAPTIVE_HIGH_CONF = .92
ADAPTIVE_MID_CONF = .78
ADAPTIVE_HIGH_MARGIN = .22
ADAPTIVE_MID_MARGIN = .12
ADAPTIVE_MOTION_THRESHOLD = .10
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
DISPLAY_FPS_LIMIT = 30


def apply_clahe(frame, clahe):
    """Enhance luminance for the Enhanced GMM-HMM detector only."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    return cv2.cvtColor(
        cv2.merge((clahe.apply(l_channel), a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )


def existing_relative_confidence(scores, sequence_length, temperature):
    """Length-normalized, temperature-softened softmax; NOT calibrated accuracy."""
    values = np.asarray(scores, dtype=np.float64)
    values = values / (max(sequence_length, 1) * temperature)
    values -= np.max(values)
    weights = np.exp(values)
    return weights / np.sum(weights)


def adaptive_required(confidence, margin, motion):
    """Conservative 2-4 prediction confirmation; moving signs require extra evidence."""
    if confidence >= ADAPTIVE_HIGH_CONF and margin >= ADAPTIVE_HIGH_MARGIN:
        required = ADAPTIVE_MIN_STREAK
    elif confidence >= ADAPTIVE_MID_CONF and margin >= ADAPTIVE_MID_MARGIN:
        required = 3
    else:
        required = ADAPTIVE_MAX_STREAK
    return min(ADAPTIVE_MAX_STREAK, required + int(motion > ADAPTIVE_MOTION_THRESHOLD))


def put(img, txt, x, y, scale=.56, color=(230, 235, 240), thickness=1):
    cv2.putText(img, str(txt), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def clipped(text, width, scale=.59):
    text = str(text)
    while text and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width:
        text = text[:-1]
    return text


def panel(img, x, title, data, color):
    y, w, h = 85, 420, 540
    cv2.rectangle(img, (x, y), (x+w, y+h), (32, 39, 51), -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (75, 85, 98), 1)
    put(img, title, x+18, y+38, .77, color, 2)
    put(img, "DETECTED LETTER", x+18, y+83, .51)
    put(img, clipped(data['letter'], w-40, 2.5), x+18, y+170, 2.5, (255,255,255), 3)
    rows = [
        ("RELATIVE CONFIDENCE", f"{data['confidence']*100:.1f}%"),
        ("RECOGNITION LATENCY", f"{data['latency']:.3f} s" if data['latency'] is not None else "--"),
        ("INFERENCE TIME", f"{data['inference_ms']:.1f} ms"),
        ("STATUS", data['status']),
        ("RECOGNIZED WORD", data['word'][-32:] or "--"),
    ]
    for i, (label, value) in enumerate(rows):
        yy = y+218+i*67
        put(img, label, x+18, yy, .48, (170,180,193))
        put(img, clipped(value, w-38, .64), x+18, yy+29, .64, (245,245,245))


def compare(cam_index=0, original_dir="models", enhanced_dir="models_enhanced",
            log_path="comparison_results.csv", existing_delay=DEFAULT_EXISTING_DELAY,
            existing_temperature=DEFAULT_EXISTING_TEMPERATURE, enhanced_clahe=True):
    if existing_delay < 0:
        raise ValueError("--existing-delay must be >= 0")
    if existing_temperature <= 0:
        raise ValueError("--existing-temperature must be > 0")
    original_models, codebook = load_original(original_dir)
    enhanced_models, thresholds = load_enhanced(enhanced_dir)
    temperature = load_confidence_temperature(enhanced_dir)
    if not original_models or not enhanced_models:
        raise RuntimeError("Both model directories must contain trained models")

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {cam_index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # May be ignored by the camera driver

    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    logfile = open(log_path, 'a', newline='', encoding='utf-8')
    writer = csv.writer(logfile)
    if logfile.tell() == 0:
        writer.writerow(['timestamp','model','letter','relative_confidence',
                         'recognition_latency_s','inference_ms','motion_normalized_units_per_s'])
        logfile.flush()

    stop = threading.Event()
    lock = threading.Lock()
    condition = threading.Condition(lock)
    shared = {'seq': 0, 'frame': None, 'timestamp': None, 'capture_fps': 0.,
              'error': None, 'old_seen': False, 'new_seen': False,
              'new_landmarks': None, 'old_landmarks': None,
              'new_landmarks_time': None, 'old_landmarks_time': None,
              'overlay_frame': None, 'overlay_timestamp': None}
    initial = lambda: dict(letter='-', confidence=0., latency=None,
                           inference_ms=0., status='READY', word='', model_fps=0.)
    data = {'old': initial(), 'new': initial()}
    # Both models use the same capture timestamp for the start of each gesture.
    gesture_start = None
    last_present = None
    epoch = 0
    motion = 0.
    last_wrist = None

    def record(which, snapshot, movement):
        with lock:
            writer.writerow([datetime.now().isoformat(timespec='milliseconds'), which,
                             snapshot['letter'], round(snapshot['confidence'],5),
                             round(snapshot['latency'],5) if snapshot['latency'] is not None else '',
                             round(snapshot['inference_ms'],3), round(movement,4)])
            logfile.flush()

    def capture_loop():
        previous = None
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                with condition:
                    shared['error'] = 'Camera stopped providing frames'
                    condition.notify_all()
                stop.set()
                break
            timestamp = time.perf_counter()
            frame = cv2.flip(frame, 1)
            with condition:
                fps = 1/(timestamp-previous) if previous is not None and timestamp > previous else 0.
                shared['capture_fps'] = (.85*shared['capture_fps'] + .15*fps
                                         if shared['capture_fps'] and fps else fps)
                shared['frame'] = frame
                shared['timestamp'] = timestamp
                shared['seq'] += 1
                condition.notify_all()
            previous = timestamp

    def model_worker(which):
        nonlocal gesture_start, last_present, epoch, motion, last_wrist
        detector = None
        clahe = (cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                 if which == 'new' and enhanced_clahe else None)
        try:
            # Each MediaPipe detector is created, used, and closed by its own worker.
            detector = (create_hands_detector(max_num_hands=1) if which == 'old'
                        else create_enhanced_hands_detector())
            obs = deque(maxlen=OW if which == 'old' else EW)
            history = deque(maxlen=ORIGINAL_STABILITY_FRAMES if which == 'old' else SMOOTHING_WINDOW)
            ema = EMAFilter(alpha=EMA_ALPHA) if which == 'new' else None
            streak, last_label, confirmed = 0, None, False
            seen_seq = 0
            local_epoch = 0
            previous_processing = None
            missed = 0
            while not stop.is_set():
                with condition:
                    condition.wait_for(lambda: stop.is_set() or shared['seq'] > seen_seq, timeout=.5)
                    if stop.is_set():
                        break
                    if shared['seq'] <= seen_seq:
                        continue
                    seen_seq = shared['seq']
                    frame = shared['frame'].copy()
                    frame_time = shared['timestamp']
                detection_frame = apply_clahe(frame, clahe) if clahe is not None else frame
                rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
                result = detector.process(rgb)
                landmarks = result.multi_hand_landmarks
                has_hand = bool(landmarks)
                # Render landmarks on the EXACT frame processed by MediaPipe.
                # The lightweight Existing HMM detector owns the visual overlay;
                # Enhanced GMM-HMM remains independent and cannot stall it.
                if which == 'old':
                    annotated = frame.copy()
                    if landmarks:
                        for hand_landmarks in landmarks:
                            draw_enhanced_landmarks(annotated, hand_landmarks)
                    with lock:
                        if shared['overlay_timestamp'] is None or frame_time >= shared['overlay_timestamp']:
                            shared['overlay_frame'] = annotated
                            shared['overlay_timestamp'] = frame_time
                current_time = time.perf_counter()
                with lock:
                    shared[which+'_seen'] = has_hand
                    # A missing frame from one detector must not prematurely reset
                    # the other recognizer. Reset only after BOTH are absent long enough.
                    if has_hand:
                        last_present = current_time
                        if gesture_start is None:
                            gesture_start = frame_time
                    if which == 'new':
                        shared['new_landmarks'] = landmarks
                        shared['new_landmarks_time'] = frame_time
                    else:
                        shared['old_landmarks'] = landmarks
                        shared['old_landmarks_time'] = frame_time
                    if last_present is not None and current_time-last_present > 0.7 and not (shared['old_seen'] or shared['new_seen']):
                        gesture_start = None
                        last_present = None
                        last_wrist = None
                        motion = 0.
                        epoch += 1
                        for d in data.values():
                            d.update(letter='-', confidence=0., latency=None, inference_ms=0.,
                                     status='READY - SHOW SIGN')
                    active_epoch = epoch
                    onset = gesture_start
                if active_epoch != local_epoch:
                    obs.clear()
                    history.clear()
                    if ema is not None:
                        ema.reset()
                    streak, last_label, confirmed = 0, None, False
                    local_epoch = active_epoch
                if not has_hand:
                    missed += 1
                    continue
                missed = 0
                if which == 'new':
                    wrist = landmarks[0].landmark[0]
                    xy = np.array([wrist.x, wrist.y])
                    with lock:
                        if last_wrist is not None:
                            p, t = last_wrist
                            dt = frame_time-t
                            if dt > 0:
                                motion = .7*motion + .3*float(np.linalg.norm(xy-p)/dt)
                        last_wrist = (xy, frame_time)
                        local_motion = motion
                else:
                    with lock:
                        local_motion = motion
                if confirmed:
                    continue
                start_inference = time.perf_counter()
                if which == 'old':
                    feature = extract_feature(landmarks[0])
                    obs.append(codebook.quantize(feature))
                    if len(obs) < 3:
                        continue
                    sequence = list(obs)
                    ranked = sorted(((letter, hmm.forward(sequence)[2])
                                     for letter,hmm in original_models.items()),
                                    key=lambda item:item[1], reverse=True)
                    probabilities = existing_relative_confidence(
                        [score for _, score in ranked], len(sequence), existing_temperature
                    )
                    best = ranked[0][0]
                    confidence = float(probabilities[0])
                    history.append(best)
                    status = 'TRACKING'
                    commit = False
                    if len(history) == ORIGINAL_STABILITY_FRAMES:
                        stable, count = Counter(history).most_common(1)[0]
                        stable_enough = (count / ORIGINAL_STABILITY_FRAMES >= .7
                                         and confidence >= ORIGINAL_CONFIDENCE_COMMIT)
                        elapsed = (time.perf_counter() - onset) if onset is not None else 0.0
                        if stable_enough and elapsed >= existing_delay:
                            best, commit = stable, True
                        elif stable_enough:
                            status = f'WAITING {max(0., existing_delay-elapsed):.2f}s'

                else:
                    feature = extract_two_hand_feature(result)
                    if feature is None:
                        continue
                    obs.append(ema.update(np.asarray(feature, dtype=np.float64)))
                    if len(obs) < MIN_SEQUENCE_LENGTH:
                        continue
                    sequence = list(obs)
                    scores, weights = {}, None
                    for letter, model in enhanced_models.items():
                        _, score, w = model.adaptive_viterbi(sequence, alpha=TEMPORAL_ALPHA)
                        scores[letter] = float(score)
                        if weights is None:
                            weights = w
                    weight_sum = max(float(np.sum(weights)), 1e-8)
                    best = max(scores, key=scores.get)
                    threshold = float(thresholds.get(best, -np.inf))
                    if THRESHOLDS_ARE_RAW and np.isfinite(threshold):
                        threshold /= max(THRESHOLD_REFERENCE_WEIGHT, 1e-8)
                    probabilities = score_confidence(scores, weights, temperature=temperature)
                    confidence = float(probabilities.get(best, 0.))
                    runner = max((p for label,p in probabilities.items() if label != best), default=0.)
                    margin = confidence - runner
                    commit = False
                    if REJECTION_ENABLED and scores[best]/weight_sum < threshold:
                        history.clear()
                        streak, last_label = 0, None
                        best, status = 'UNKNOWN', 'REJECTED'
                    else:
                        history.append(best)
                        stable = Counter(history).most_common(1)[0][0]
                        if stable == last_label:
                            streak += 1
                        else:
                            last_label, streak = stable, 1
                        required = adaptive_required(confidence, margin, local_motion)
                        status = f'ADAPTIVE {streak}/{required} | margin {margin:.2f}'
                        commit = best == stable and streak >= required
                inference_ms = (time.perf_counter()-start_inference)*1000
                finished = time.perf_counter()
                with lock:
                    # Ignore stale results from before a hand-release reset.
                    if local_epoch != epoch:
                        continue
                    d = data[which]
                    d.update(letter=best, confidence=confidence, inference_ms=inference_ms,
                             status=status)
                    if previous_processing is not None and finished > previous_processing:
                        instant = 1/(finished-previous_processing)
                        d['model_fps'] = (.85*d['model_fps'] + .15*instant
                                          if d['model_fps'] else instant)
                    previous_processing = finished
                    if commit and not confirmed:
                        confirmed = True
                        d['latency'] = finished-onset if onset is not None else None
                        d['word'] += best
                        d['status'] = 'CONFIRMED - REMOVE HAND'
                        snapshot = dict(d)
                    else:
                        snapshot = None
                if snapshot is not None:
                    record('Existing HMM' if which == 'old' else 'Enhanced GMM-HMM',
                           snapshot, local_motion)
        except Exception as exc:
            with condition:
                shared['error'] = f'{which} worker error: {exc}'
                condition.notify_all()
            stop.set()
        finally:
            if detector is not None:
                detector.close()

    workers = [threading.Thread(target=capture_loop, name='camera', daemon=True),
               threading.Thread(target=model_worker, args=('old',), name='existing-hmm', daemon=True),
               threading.Thread(target=model_worker, args=('new',), name='enhanced-gmm-hmm', daemon=True)]
    for worker in workers:
        worker.start()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1500, 850)
    try:
        while not stop.is_set():
            with lock:
                frame = shared['frame'].copy() if shared['frame'] is not None else None
                capture_fps = shared['capture_fps']
                old = dict(data['old'])
                new = dict(data['new'])
                movement = motion
                error = shared['error']
                # Frame-synchronized annotated preview; raw camera is fallback.
                overlay_landmarks = shared['new_landmarks']
                overlay_time = shared['new_landmarks_time']
                if not overlay_landmarks:
                    overlay_landmarks = shared['old_landmarks']
                    overlay_time = shared['old_landmarks_time']
                camera_time = shared['timestamp']
                exact_overlay = shared['overlay_frame']
                exact_overlay_time = shared['overlay_timestamp']
            canvas = np.full((850,1500,3), (19,24,33), dtype=np.uint8)
            put(canvas, 'FSL LIVE MODEL COMPARISON', 30,48,1.04,(255,255,255),2)
            put(canvas, f'CAMERA: {capture_fps:.1f} FPS', 1220,47,.62)
            if frame is not None:
                # Never paint landmark coordinates from an older frame onto
                # the latest frame: this caused the offset/jitter in the video.
                # Instead show the original frame + landmarks as a matched pair.
                if (exact_overlay is not None and exact_overlay_time is not None
                        and camera_time is not None
                        and 0 <= camera_time - exact_overlay_time <= 0.22):
                    frame = exact_overlay
                fh,fw = frame.shape[:2]
                factor = min(560/fw, 420/fh)
                sw,sh = max(1,int(fw*factor)), max(1,int(fh*factor))
                scaled = cv2.resize(frame,(sw,sh))
                cx,cy = 26+(560-sw)//2,85+(420-sh)//2
                canvas[cy:cy+sh,cx:cx+sw] = scaled
            cv2.rectangle(canvas,(26,85),(586,505),(88,98,110),1)
            put(canvas,'LIVE CAMERA (FRAME-SYNCED HANDS)',28,540,.64)
            put(canvas,f'Hand movement: {movement:.3f} normalized units/s',28,576,.54)
            put(canvas,f'Existing processing: {old["model_fps"]:.1f} FPS',28,615,.56)
            put(canvas,f'Enhanced processing: {new["model_fps"]:.1f} FPS',28,648,.56)
            put(canvas,'Preview FPS is not recognition FPS.',28,687,.52,(145,188,255))
            put(canvas,f'Existing delay: {existing_delay:.2f}s | score temperature: {existing_temperature:g}',28,720,.47)
            panel(canvas,610,'EXISTING HMM',old,(255,198,114))
            panel(canvas,1050,'ENHANCED GMM-HMM',new,(126,235,163))
            put(canvas,f'Enhanced CLAHE: {"ON" if enhanced_clahe else "OFF"}',28,751,.50)
            if old['latency'] is not None and new['latency'] is not None:
                put(canvas,f'LATENCY DIFFERENCE (Existing - Enhanced): {old["latency"]-new["latency"]:+.3f} s',610,673,.59)
            put(canvas,'Q = Quit    C = Clear words    Remove hand before next gesture',28,810,.65)
            if error:
                put(canvas,clipped(error,1400,.6),28,775,.6,(90,90,255))
            try:
                _,_,vw,vh = cv2.getWindowImageRect(WINDOW_NAME)
            except cv2.error:
                vw,vh = 1500,850
            vw,vh = max(vw,320),max(vh,240)
            scale = min(vw/1500,vh/850)
            nw,nh = max(1,int(1500*scale)),max(1,int(850*scale))
            image = cv2.resize(canvas,(nw,nh),interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            viewport = np.full((vh,vw,3),(19,24,33),dtype=np.uint8)
            x,y = (vw-nw)//2,(vh-nh)//2
            viewport[y:y+nh,x:x+nw] = image
            cv2.imshow(WINDOW_NAME,viewport)
            key = cv2.waitKey(max(1,int(1000/DISPLAY_FPS_LIMIT))) & 0xff
            if key in (ord('q'),27):
                break
            if key == ord('c'):
                with lock:
                    data['old']['word'] = ''
                    data['new']['word'] = ''
        if shared['error']:
            print('Comparison stopped:',shared['error'])
    finally:
        stop.set()
        with condition:
            condition.notify_all()
        cap.release()
        for worker in workers:
            worker.join(timeout=3)
        logfile.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cam',type=int,default=0)
    parser.add_argument('--original-models-dir',default='models')
    parser.add_argument('--enhanced-models-dir',default='models_enhanced')
    parser.add_argument('--log',default='comparison_results.csv')
    parser.add_argument('--existing-delay',type=float,default=DEFAULT_EXISTING_DELAY,
                        help='Optional minimum seconds before Existing HMM confirms a sign (default: 0, no artificial delay)')
    parser.add_argument('--existing-temperature',type=float,default=DEFAULT_EXISTING_TEMPERATURE,
                        help='Softens Existing HMM relative confidence, not calibrated (default: 3.0)')
    parser.add_argument('--no-enhanced-clahe',action='store_true',
                        help='Disable CLAHE in Enhanced GMM-HMM detector for comparison')
    args = parser.parse_args()
    compare(args.cam,args.original_models_dir,args.enhanced_models_dir,args.log,
            existing_delay=args.existing_delay,
            existing_temperature=args.existing_temperature,
            enhanced_clahe=not args.no_enhanced_clahe)

