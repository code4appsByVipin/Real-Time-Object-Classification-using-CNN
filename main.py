import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("mnist_cnn.h5")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # ROI box
    x, y, w, h = 100, 100, 200, 200

    cv2.rectangle(frame, (x, y), (x+w, y+h),
                  (0,255,0), 2)

    roi = frame[y:y+h, x:x+w]

    # Preprocess
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28,28))

    normalized = resized.astype("float32") / 255.0
    normalized = normalized.reshape(1,28,28,1)

    # Prediction
    prediction = model.predict(normalized, verbose=0)
    digit = np.argmax(prediction)

    cv2.putText(
        frame,
        f"Prediction: {digit}",
        (50,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("MNIST Real-Time Prediction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()