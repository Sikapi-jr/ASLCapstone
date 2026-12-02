from unittest import case
import joblib
from matplotlib import text
import mediapipe as mp
import cv2
import time
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from dataset import normalize      # the SAME function used in training


model = joblib.load("models/letter_classifier.joblib")
model.n_jobs = 1                    # see note below
#Load model from models/hand_landmarker.task
base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)
def draw_lines(result, imageCV):
    #result.hand_landmarks is a list of hands, each hand is a list of 21 landmarks
    #0 = wrist
    #Thumb:  1, 2, 3, 4       (4 = thumb tip)
    #Index:  5, 6, 7, 8       (8 = index tip)
    #Middle: 9, 10, 11, 12
    #Ring:   13, 14, 15, 16
    #Pinky:  17, 18, 19, 20
    #So to get the wrist landmark of the first hand, you can do:...
    if not result.hand_landmarks:
        return
    hand = result.hand_landmarks[0]           # first (and only) hand
    #print("Number of landmarks:", len(hand))  # should be 21
    #print("Wrist:", hand[0].x, hand[0].y, hand[0].z)

    #To connect the landmarks to the image, we need to convert the normalized coordinates to pixel coordinates. The normalized coordinates
    #are in the range [0, 1], so we multiply by the image width and height to get pixel coordinates.
    #Note: we draw on the OpenCV BGR frame (writable). mp_image.numpy_view() is read-only, so cv2.line can't draw on it.
    image_height = imageCV.shape[0] #height
    image_width = imageCV.shape[1] #width
    points = []
    for lm in hand:
        px = int(lm.x * image_width)
        py = int(lm.y * image_height)
        points.append((px, py))
    sample = np.array([[lm.x, lm.y, lm.z] for lm in hand])

    features = normalize(sample, aspect=frame.shape[1] / frame.shape[0])

    if features is not None:
        probs = model.predict_proba(features.reshape(1, -1))[0]
        best = probs.argmax()
        letter = model.classes_[best]
        confidence = probs[best]
    text = f"{letter} ({confidence:.0%})"
    cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
            2, (0, 255, 0), 3)
    #We must connect the dots of the landmarks together to visualize the hand. 
    #The connections are defined in the HAND_CONNECTIONS list, which contains pairs of indices that represent the connections between landmarks.
    #(0,1) means connect landmark 0 to landmark 1, (1,2) means connect landmark 1 to landmark 2, and so on.
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),         # index
        (9, 10), (10, 11), (11, 12),            # middle
        (13, 14), (14, 15), (15, 16),           # ring
        (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
        (5, 9), (9, 13), (13, 17),              # across the palm
    ]

    for a, b in HAND_CONNECTIONS:
        cv2.line(imageCV, points[a], points[b], (0, 255, 0), 2)

#Open Webcam with OpenCV
cap = cv2.VideoCapture(0)

start = time.monotonic()

while True:
    ok, frame = cap.read()
    if not ok:
        print("Ignoring empty camera frame.")
        break

    frame = cv2.flip(frame, 1)  # Flip the frame horizontally for a selfie-view display.
        
    # OpenCV gives BGR, MediaPipe wants RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp_ms = int((time.monotonic() - start) * 1000)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        draw_lines(result, frame)
    print(frame.shape)   # (height, width, 3)
    cv2.imshow("Hand", frame)
    if cv2.waitKey(1) & 0xFF == ord("0"):   # press 0 to quit
        break
