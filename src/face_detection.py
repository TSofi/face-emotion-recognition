import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# Вибір пристрою
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ініціалізація моделі без pretrained вагів
model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 7)
model = model.to(device)

# Завантаження твоїх вагів
model_path = os.path.join(os.path.dirname(__file__), "models", "emotion_model.pth")
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Класи емоцій
classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Трансформації для входу
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def run_face_detection():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
            face_tensor = transform(face_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(face_tensor)
                _, pred = torch.max(output, 1)
                emotion = classes[pred.item()]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1
            thickness = 2
            text_size = cv2.getTextSize(emotion, font, font_scale, thickness)[0]
            text_x = x
            text_y = y - 10 if y - 10 > 10 else y + 10
            cv2.putText(frame, emotion, (text_x, text_y), font, font_scale, (0, 0, 0), thickness + 2)
            cv2.putText(frame, emotion, (text_x, text_y), font, font_scale, (255, 105, 180), thickness)

        cv2.imshow('Face Detection', frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC для виходу
            break

    cap.release()
    cv2.destroyAllWindows()
