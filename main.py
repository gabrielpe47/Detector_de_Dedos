import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    
    if not hand_landmarks_list:
        return rgb_image

    annotated_image = rgb_image.copy()
    height, width, _ = annotated_image.shape

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),               
        (0, 5), (5, 6), (6, 7), (7, 8),               
        (5, 9), (9, 10), (10, 11), (11, 12),          
        (9, 13), (13, 14), (14, 15), (15, 16),         
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) 
    ]

    for hand_landmarks in hand_landmarks_list:
        for connection in HAND_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]
            
            start_point = (int(hand_landmarks[start_idx].x * width), int(hand_landmarks[start_idx].y * height))
            end_point = (int(hand_landmarks[end_idx].x * width), int(hand_landmarks[end_idx].y * height))
            
            cv.line(annotated_image, start_point, end_point, (0, 255, 0), 2)

        for landmark in hand_landmarks:
            cx, cy = int(landmark.x * width), int(landmark.y * height)
            cv.circle(annotated_image, (cx, cy), 5, (0, 0, 255), cv.FILLED)

    return annotated_image

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options, 
    num_hands=2, 
    min_hand_detection_confidence=0.7, 
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)

landmarker = vision.HandLandmarker.create_from_options(options)

def count(landmarks):
    fingers = []
    fingers.append(landmarks[4].x < landmarks[3].x)
    for tip in [8,12,16,20]:
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y)
    return fingers.count(True)

cap = cv.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Erro ao acessar a webcam.")
        break
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    detection_result = landmarker.detect(mp_image)
    
    frame_processado = draw_landmarks_on_image(frame, detection_result)

    if detection_result.hand_landmarks:
        total_fingers = 0
        for hand_idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
            n = count(hand_landmarks)
            total_fingers += n
        
        cv.putText(
            frame_processado,
            f'Dedos: {total_fingers}',
            (10, frame_processado.shape[0] - 10),  
            cv.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),                         
            3,
            cv.LINE_AA
        )

    cv.imshow('Detector de Dedos', frame_processado)
    cv.waitKey(1)