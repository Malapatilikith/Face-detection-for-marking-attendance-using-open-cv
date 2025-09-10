import cv2
import os
import numpy as np
from .models import Student
from django.conf import settings
import csv
import datetime

# Haar cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# Paths
FACES_DIR = os.path.join(settings.MEDIA_ROOT, "faces")
TRAINER_PATH = os.path.join(settings.MEDIA_ROOT, "trainer.yml")
ATTENDANCE_CSV = os.path.join(settings.MEDIA_ROOT, "attendance.csv")

os.makedirs(FACES_DIR, exist_ok=True)


# capture_face_image: capture and save one face image for roll_no
def capture_face_image(roll_no):
    cap = cv2.VideoCapture(0)
    saved_path = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(150, 150)
        )

        for (x, y, w, h) in faces:
            # draw rectangle for preview
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (300, 300))  # bigger face image
            saved_path = os.path.join(FACES_DIR, f"{roll_no}.png")
            cv2.imwrite(saved_path, face_img)

            cap.release()
            cv2.destroyAllWindows()
            return saved_path

        cv2.imshow("Register - Align your face (Press q to cancel)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved_path


# train_recognizer: train LBPH from saved student images
def train_recognizer():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    image_paths = []
    labels = []
    students = Student.objects.all()
    for student in students:
        img_path = student.image_path
        if os.path.exists(img_path):
            image_paths.append(img_path)
            try:
                labels.append(int(student.roll_no))
            except:
                labels.append(abs(hash(student.roll_no)) % 100000)

    if len(image_paths) == 0:
        return False

    faces = []
    for p in image_paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        faces.append(img)

    recognizer.train(faces, np.array(labels))
    recognizer.write(TRAINER_PATH)
    return True


# register_face: capture, save student and retrain
def register_face(name, roll_no):
    try:
        int(roll_no)
        numeric_roll = roll_no
    except:
        numeric_roll = str(abs(hash(roll_no)) % 100000)

    saved_path = capture_face_image(numeric_roll)
    if saved_path is None:
        return False, "Face not captured"

    student, created = Student.objects.get_or_create(
        roll_no=numeric_roll,
        defaults={"name": name, "image_path": saved_path},
    )
    if not created:
        student.name = name
        student.image_path = saved_path
        student.save()

    trained = train_recognizer()
    return True, "Registered and trained" if trained else (True, "Registered but not enough data")


# mark_attendance: capture frame and predict
def mark_attendance(recognizer_threshold=70):
    if not os.path.exists(TRAINER_PATH):
        return False, "Recognizer not trained"

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_PATH)

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return False, "Camera not available"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=4,
        minSize=(150, 150)
    )

    result = "No face detected"
    for (x, y, w, h) in faces:
        face_img = gray[y:y + h, x:x + w]
        face_img = cv2.resize(face_img, (300, 300))

        label, confidence = recognizer.predict(face_img)
        if confidence < recognizer_threshold:
            roll = str(label)
            try:
                student = Student.objects.get(roll_no=roll)
                result = f"Attendance marked for {student.name} ({student.roll_no})"

                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                os.makedirs(os.path.dirname(ATTENDANCE_CSV), exist_ok=True)
                write_header = not os.path.exists(ATTENDANCE_CSV)

                with open(ATTENDANCE_CSV, "a", newline="") as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(["timestamp", "name", "roll_no"])
                    writer.writerow([now, student.name, student.roll_no])

                cap.release()
                cv2.destroyAllWindows()
                return True, result
            except Student.DoesNotExist:
                result = "Recognized, but student not in DB"
        else:
            result = "Face not confident enough"

    cap.release()
    cv2.destroyAllWindows()
    return False, result
