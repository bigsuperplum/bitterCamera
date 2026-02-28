from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2
import base64
import dlib
import os
from PIL import Image, ImageDraw, ImageFont

# 获取当前文件所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# bitter_camera 目录（复用其资源）
RESOURCE_DIR = os.path.join(os.path.dirname(BASE_DIR), "bitter_camera")

# 创建 Flask 应用实例并启用 CORS
app = Flask(__name__, static_folder="static")
CORS(app, resources={r"/*": {"origins": "*"}})

# 加载人脸检测器和关键点预测器
detector = dlib.get_frontal_face_detector()
# dlib 无法处理含中文字符的路径，使用相对路径
predictor_path = "shape_predictor_68_face_landmarks.dat"
predictor = dlib.shape_predictor(predictor_path)


def base64_to_image(base64_str):
    try:
        # 去掉可能的 data:image/... 前缀
        if "," in base64_str:
            base64_str = base64_str.split(",")[1]
        img_data = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print("Error converting base64 to image:", str(e))
        return None


def image_to_base64(image):
    try:
        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        base64_str = base64.b64encode(buffer).decode("utf-8")
        return base64_str
    except Exception as e:
        print("Error converting image to base64:", str(e))
        return None


def apply_bitter_face(img, style, intensity=1.0):
    h, w = img.shape[:2]
    oh, ow = h, w
    while w < 300 and w != 0:
        w *= 2
        h *= 2
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoise = cv2.GaussianBlur(gray, (5, 5), 0)
    faces = detector(denoise)
    if len(faces) == 0:
        print("No face detected!")
        return cv2.resize(img, (ow, oh), interpolation=cv2.INTER_LINEAR)

    for face in faces:
        landmarks = predictor(gray, face)
        points = np.array([[p.x, p.y] for p in landmarks.parts()])

        if style == "style1":
            img = apply_style1(img, points, intensity)
        elif style == "style2":
            img = apply_style2(img, points, intensity)
        elif style == "style3":
            img = apply_style3(img, points, intensity)

    img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_LINEAR)
    return img


def get_boundary(points):
    x = points[:, 0]
    y = points[:, 1]
    left = np.min(x)
    right = np.max(x)
    top = np.min(y)
    bottom = np.max(y)
    return left - 1, right + 1, top - 1, bottom + 1


def apply_style1(img, points, intensity):
    left_eye = points[36:42]
    right_eye = points[42:48]
    nose = points[27:36]

    left, right, top, bottom = get_boundary(points)
    max_dist = int((right - left) / 2)

    h, w = img.shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w]

    # 左眼下垂
    x, y = left_eye[3]
    dist = np.sqrt((grid_x - x) ** 2 + (grid_y - y) ** 2)
    mask_eyel = (dist < max_dist) & (grid_x < x)
    grid_y[mask_eyel] = grid_y[mask_eyel] - np.abs(
        intensity * (grid_x[mask_eyel] - x) * (max_dist - dist[mask_eyel]) / max_dist
    )

    # 右眼下垂
    x, y = right_eye[0]
    dist = np.sqrt((grid_x - x) ** 2 + (grid_y - y) ** 2)
    mask_eyer = (dist < max_dist) & (grid_x > x)
    grid_y[mask_eyer] = grid_y[mask_eyer] - np.abs(
        intensity * (grid_x[mask_eyer] - x) * (max_dist - dist[mask_eyer]) / max_dist
    )

    # 鼻子区域拉伸
    x, y, bw, bh = cv2.boundingRect(nose)
    c_x, c_y = x + bw // 2, y + bh // 2
    dist = np.sqrt((grid_x - c_x) ** 2 + (grid_y - c_y) ** 2)
    mask = (dist < max_dist) & (grid_y > c_y) & (grid_x > left) & (grid_x < right)
    grid_y[mask] = grid_y[mask] - np.abs(
        intensity * (grid_y[mask] - c_y) * (max_dist - dist[mask]) / max_dist
    )
    mask_nose_l = mask & (grid_x < c_x)
    grid_x[mask_nose_l] = grid_x[mask_nose_l] + np.abs(
        intensity
        * (1 + (max_dist - dist[mask_nose_l]) / max_dist)
        * (grid_x[mask_nose_l] - left)
        / (c_x - left)
    )
    mask_nose_r = mask & (grid_x > c_x)
    grid_x[mask_nose_r] = grid_x[mask_nose_r] - np.abs(
        intensity
        * (1 + (max_dist - dist[mask_nose_r]) / max_dist)
        * (right - grid_x[mask_nose_r])
        / (right - c_x)
    )

    return cv2.remap(
        img, grid_x.astype(np.float32), grid_y.astype(np.float32), cv2.INTER_LINEAR
    )


def apply_style2(img, points, intensity):
    left_eye = points[36:42]
    right_eye = points[42:48]
    nose = points[27:36]
    mouth = points[48:60]
    l_x, l_y = left_eye[0]
    r_x, r_y = right_eye[3]
    k = (r_y - l_y) / (r_x - l_x) if (r_x - l_x) != 0 else 0
    angle = -np.degrees(np.arctan(k))

    left, right, top, bottom = get_boundary(points)
    max_dist = int((right - left) / 2)

    h, w = img.shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w]

    # 鼻子横向拉伸
    nose_center_x = np.mean(nose[:, 0])
    nose_center_y = np.mean(nose[:, 1])
    nose_radius = int(max_dist * 0.4)
    dist_nose = np.sqrt((grid_x - nose_center_x) ** 2 + (grid_y - nose_center_y) ** 2)
    mask_nose = dist_nose < nose_radius

    left_mask = mask_nose & (grid_x < nose_center_x)
    right_mask = mask_nose & (grid_x >= nose_center_x)
    stretch_factor = (nose_radius - dist_nose) / nose_radius

    grid_x[left_mask] = grid_x[left_mask] + intensity * (nose_center_x - grid_x[left_mask]) * stretch_factor[left_mask]
    grid_x[right_mask] = grid_x[right_mask] - intensity * (grid_x[right_mask] - nose_center_x) * stretch_factor[right_mask]

    # 嘴巴横向拉伸
    mouth_center_x = np.mean(mouth[:, 0])
    mouth_center_y = np.mean(mouth[:, 1])
    mouth_radius = int(max_dist * 0.8)
    dist_mouth = np.sqrt((grid_x - mouth_center_x) ** 2 + (grid_y - mouth_center_y) ** 2)
    mask_mouth = dist_mouth < mouth_radius

    mouth_left = mask_mouth & (grid_x < mouth_center_x)
    mouth_right = mask_mouth & (grid_x >= mouth_center_x)
    mouth_stretch = (mouth_radius - dist_mouth) / mouth_radius

    grid_x[mouth_left] = grid_x[mouth_left] + intensity * 1.0 * (mouth_center_x - grid_x[mouth_left]) * mouth_stretch[mouth_left]
    grid_x[mouth_right] = grid_x[mouth_right] - intensity * 1.0 * (grid_x[mouth_right] - mouth_center_x) * mouth_stretch[mouth_right]

    # 纵向拉伸
    mouth_top = mask_mouth & (grid_y < mouth_center_y)
    mouth_bottom = mask_mouth & (grid_y >= mouth_center_y)

    vertical_intensity = intensity * 0.7
    grid_y[mouth_top] = grid_y[mouth_top] + vertical_intensity * (mouth_center_y - grid_y[mouth_top]) * mouth_stretch[mouth_top]
    grid_y[mouth_bottom] = grid_y[mouth_bottom] - vertical_intensity * (grid_y[mouth_bottom] - mouth_center_y) * mouth_stretch[mouth_bottom]

    # 添加文字特效
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    font_path = "font_family/方正喵呜体.ttf"
    face_width = right - left
    font_size = int(face_width * 0.2)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    text = "真的会谢!!"
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    face_center_x = (left + right) / 2
    face_center_y = (top + bottom) / 2
    face_height = bottom - top
    y = top - text_height - 0.37 * face_height
    x = face_center_x - text_width / 2 + k * (face_center_y - y)

    text_image = Image.new('RGBA', (text_width, text_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_image)
    draw.text((0, 0), text, fill=(124, 141, 89), font=font, align='center', stroke_width=3, stroke_fill='black')
    rotated_text_image = text_image.rotate(angle, expand=True)
    pil_img.paste(rotated_text_image, (int(x), int(y)), rotated_text_image)

    # 叠加汗滴图片
    sweat_path = "static/images/sweat.png"
    if os.path.exists(sweat_path):
        overlay_img = Image.open(sweat_path).convert("RGBA")
        overlay_img = overlay_img.resize((int(face_width * 0.15), int(face_height * 0.15))).rotate(angle, expand=True)
        ow = overlay_img.size[0]
        ox = x + text_width - ow
        oy = y + text_height * 1.4
        pil_img.paste(overlay_img, (int(ox), int(oy)), overlay_img)

    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    return cv2.remap(
        img, grid_x.astype(np.float32), grid_y.astype(np.float32), cv2.INTER_LINEAR
    )


def d(x, y, k, b):
    dist = np.abs(k * x - y + b)
    while max(dist) > 3:
        dist /= 2
    return dist


def apply_style3(img, points, intensity):
    left_brow = points[17:22]
    right_brow = points[22:27]
    mouth = points[48:60]

    left, right, top, bottom = get_boundary(points)
    max_dist = int((right - left) / 7 * 2)

    h, w = img.shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w]

    # 左眉上挑
    x, y = left_brow[3]
    dist = np.sqrt((grid_x - x) ** 2 + (grid_y - y) ** 2)
    mask_browl = (dist < max_dist) & (grid_x > x)
    grid_y[mask_browl] = grid_y[mask_browl] + np.abs(
        intensity * (grid_x[mask_browl] - x) * (max_dist - dist[mask_browl]) / max_dist
    )

    # 右眉上挑
    x, y = right_brow[1]
    dist = np.sqrt((grid_x - x) ** 2 + (grid_y - y) ** 2)
    mask_browr = (dist < max_dist) & (grid_x < x)
    grid_y[mask_browr] = grid_y[mask_browr] + np.abs(
        intensity * (grid_x[mask_browr] - x) * (max_dist - dist[mask_browr]) / max_dist
    )

    # 嘴部两端纵向拉伸
    xl, yl = mouth[0]
    xr, yr = mouth[6]
    max_dist = np.sqrt((yr - yl) ** 2 + (xr - xl) ** 2) // 3
    delta = max_dist / 2

    k = (yr - yl) / (xr - xl) if (xr - xl) != 0 else 0
    b = yl - k * xl

    xl += delta
    yl += delta * k
    dist = np.sqrt((grid_x - xl) ** 2 + (grid_y - yl) ** 2)
    mask_mouthl = dist < max_dist
    grid_y[mask_mouthl] = grid_y[mask_mouthl] - (
        intensity
        * (max_dist - dist[mask_mouthl])
        / max_dist
        * (grid_y[mask_mouthl] - yl)
        * d(grid_x[mask_mouthl], grid_y[mask_mouthl], k, b)
    )

    xr -= delta
    yr -= delta * k
    dist = np.sqrt((grid_x - xr) ** 2 + (grid_y - yr) ** 2)
    mask_mouthr = dist < max_dist
    grid_y[mask_mouthr] = grid_y[mask_mouthr] - (
        intensity
        * (max_dist - dist[mask_mouthr])
        / max_dist
        * (grid_y[mask_mouthr] - yr)
        * d(grid_x[mask_mouthr], grid_y[mask_mouthr], k, b)
    )

    return cv2.remap(
        img, grid_x.astype(np.float32), grid_y.astype(np.float32), cv2.INTER_LINEAR
    )


# ====== 路由 ======

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/camera")
def camera_page():
    return send_from_directory("static", "camera.html")


@app.route("/edit")
def edit_page():
    return send_from_directory("static", "edit.html")


@app.route("/test", methods=["GET"])
def test():
    return "Server is running OK!"


@app.route("/apply_filter", methods=["POST"])
def apply_filter():
    try:
        data = request.json
        if not data or "image" not in data or "style" not in data:
            return jsonify({"error": "Missing required parameters"}), 400

        image_b64 = data["image"]
        style = data["style"]
        intensity = float(data.get("intensity", 1.0))

        image = base64_to_image(image_b64)
        if image is None:
            return jsonify({"error": "Invalid image data"}), 400

        result = apply_bitter_face(image, style, intensity)

        result_b64 = image_to_base64(result)
        if result_b64 is None:
            return jsonify({"error": "Failed to process image"}), 500

        return jsonify({"image": result_b64})

    except Exception as e:
        print("错误:", str(e))
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"资源目录: {RESOURCE_DIR}")
    print(f"静态文件目录: {os.path.join(BASE_DIR, 'static')}")
    app.run(host="0.0.0.0", port=5000, debug=True)
