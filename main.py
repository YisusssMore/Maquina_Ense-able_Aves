import numpy as np
import tensorflow as tf
from PIL import Image

def detect_bird(image_path, model_path, labels_path):

    model = tf.keras.models.load_model(model_path, compile=False)

    with open(labels_path, "r") as f:
        labels = [line.strip() for line in f.readlines()]

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.asarray(image).astype(np.float32)
    image_array = (image_array / 127.5) - 1
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array)
    index = np.argmax(prediction)
    class_name = labels[index]
    confidence = float(prediction[0][index])

    return class_name, confidence


#* Recomendación de comidas según el tipo de ave
def recommend_treats(bird_name):
    bird_name = bird_name.lower()

    if "paloma" in bird_name:
        return (
            "Golosinas recomendadas para palomas:\n"
            "- Garbanzos\n- Trigo\n- Cebada\n- Semillas\n"
            "- Trigo sarraceno\n- Mijo\n- Guisantes\n- Lentejas\n"
            "- Otros cereales secos"
        )

    elif "gorrion" in bird_name or "gorrión" in bird_name:
        return (
            "Golosinas recomendadas para gorriones:\n"
            "- Maíz partido\n- Granos de cereales\n- Avena\n"
            "- Trigo\n- Arroz\n- Insectos secos"
        )

    elif "colibri" in bird_name:
        return (
            "Golosinas recomendadas para colibries:\n"
            "- Agua con azúcar blanca\n"
            "- Pequeños insectos (mosquitos, pulgones)\n"
            " Nunca dar miel, azúcar morena ni colorantes"
        )

    else:
        return "No hay recomendaciones disponibles para esta ave."


#* Texto de la bienvenida y solicitud de la imagen

print("Identificador de Aves")
print("Escribe el nombre de la imagen que está en esta carpeta.")
print("Ejemplo: paloma.jpg\n")

image_path = input("Nombre de la imagen: ")

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"

try:
    bird, confidence = detect_bird(image_path, MODEL_PATH, LABELS_PATH)

    print("\n✅ Ave identificada:")
    print(f"Tipo: {bird}")
    print(f"Probabilidad: {confidence * 100:.2f}%\n")

    print(" Recomendación de golosinas:")
    print(recommend_treats(bird))

except FileNotFoundError:
    print("\n Error: No se encontró la imagen. Revisa el nombre.")
except Exception as e:
    print("\n Ocurrió un error:", e)
