import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

img = cv2.imread("test.jpg")
if img is None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)

results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
print("Success" if results else "Fail")
