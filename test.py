from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import cv2

from playsound import playsound

frequency = 2500
duration = 1000

def eyeAspectRatio(eye):
    # Vertical (செங்குத்து புள்ளிகளுக்கு இடையேயான தூரம்)
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # Horizontal (கிடைமட்ட புள்ளிகளுக்கு இடையேயான தூரம்)
    C = dist.euclidean(eye[0], eye[3])
    
    ear = (A + B) / (2.0 * C)
    return ear

count = 0
earThresh = 0.3 # கண் மூடியுள்ளதா என அறியும் Threshold அளவு
earFrames = 48  # தொடர்ந்து எத்தனை பிரேம்கள் கண் மூடி இருக்க வேண்டும் (அலாரத்திற்கு)
shapePredictor = "/model/shape_predictor_68_face_landmarks.dat"  # dlib மாடல் கோப்பின் பாதை

# கேமரா மற்றும் dlib மாடல்களை தயார் செய்தல்
cam = cv2.VideoCapture(0)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(shapePredictor)

# இடது மற்றும் வலது கண்களுக்கான புள்ளிகளின் குறியீடுகளைப் பெறுதல்
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

while True:
    _, frame = cam.read()
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # முகத்தைக் கண்டறிதல்
    rects = detector(gray, 0)
    
    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)
        
        # கண்களின் புள்ளிகளைப் பிரித்தெடுத்தல்
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        
        # இரு கண்களுக்கும் EAR கணக்கிடுதல்
        leftEAR = eyeAspectRatio(leftEye)
        rightEAR = eyeAspectRatio(rightEye)
        
        # சராசரி EAR
        ear = (leftEAR + rightEAR) / 2.0
        
        # கண்களைச் சுற்றி வரைபடம் வரைதல் (Visualizing)
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        
        # தூக்கம் கண்டறியும் லாஜிக்
        if ear < earThresh:
            count += 1
            if count >= earFrames:
                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                # விண்டோஸ் சிஸ்டமில் அலாரம் சத்தம் எழுப்ப
                playsound('/model/alarm.wav')
        else:
            count = 0
            
        cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
    # அவுட்புட் விண்டோவை காட்டுதல்
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    
    # 'q' பிரஸ் செய்தால் புரோகிராம் முடிவடையும்
    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()