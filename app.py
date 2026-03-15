from flask import Flask, render_template, request, send_file
from PIL import Image, ImageOps
import cv2
import numpy as np
from rembg import remove
import io
import base64

app = Flask(__name__)

SIZES = {
    "3x4": (354, 472),
    "5x5": (500, 500)
}


def frame_face_for_document(img):
    """Detecta o rosto e recorta a imagem com enquadramento adequado para documentos."""
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        # Sem rosto detectado, retorna a imagem original
        return img

    # Usar o maior rosto detectado
    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]

    img_w, img_h = img.size
    face_cx = x + w // 2

    # Expansão para enquadramento de documento:
    # - 55% acima do topo da face detectada (testa + cabelo)
    # - 15% abaixo do mento
    head_top    = y - int(h * 0.55)
    head_bottom = y + h + int(h * 0.15)
    head_h = head_bottom - head_top

    # O rosto/cabeça deve ocupar ~75% da altura total do enquadramento
    frame_h = int(head_h / 0.75)
    frame_w = frame_h  # quadrado; ImageOps.fit cuidará do aspecto final

    # 8% de espaço acima da cabeça (padrão ICAO)
    frame_top  = head_top - int(frame_h * 0.08)
    frame_left = face_cx - frame_w // 2

    # Limitar às bordas da imagem
    frame_top  = max(0, frame_top)
    frame_left = max(0, frame_left)
    frame_bottom = min(img_h, frame_top + frame_h)
    frame_right  = min(img_w, frame_left + frame_w)

    # Reajustar se atingiu a borda
    if frame_bottom - frame_top < frame_h:
        frame_top = max(0, frame_bottom - frame_h)
    if frame_right - frame_left < frame_w:
        frame_left = max(0, frame_right - frame_w)

    return img.crop((frame_left, frame_top, frame_right, frame_bottom))


def process_document_photo(image_bytes):

    # Remove fundo com IA
    no_bg = remove(image_bytes)

    img = Image.open(io.BytesIO(no_bg)).convert("RGBA")

    # Fundo branco
    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(background, img)

    img = img.convert("RGB")

    # Converter para OpenCV
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Corrigir iluminação
    lab = cv2.cvtColor(cv_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    cv_img = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Suavizar iluminação
    cv_img = cv2.bilateralFilter(cv_img, 9, 75, 75)

    # Converter de volta para PIL
    final = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

    return final


@app.route("/", methods=["GET", "POST"])
def index():

    preview = None
    size_selected = "3x4"

    if request.method == "POST":

        file = request.files["photo"]
        size_selected = request.form["size"]

        if file:

            image_bytes = file.read()

            img = process_document_photo(image_bytes)
            img = frame_face_for_document(img)

            img = ImageOps.fit(img, SIZES[size_selected], Image.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            buffer.seek(0)

            preview = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return render_template(
        "index.html",
        preview=preview,
        size=size_selected
    )


@app.route("/download", methods=["POST"])
def download():

    file = request.files["photo"]
    size = request.form["size"]

    image_bytes = file.read()

    img = process_document_photo(image_bytes)
    img = frame_face_for_document(img)

    img = ImageOps.fit(img, SIZES[size], Image.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    buffer.seek(0)

    return send_file(
        buffer,
        mimetype="image/jpeg",
        as_attachment=True,
        download_name="foto_documento.jpg"
    )


if __name__ == "__main__":
    app.run(debug=True)