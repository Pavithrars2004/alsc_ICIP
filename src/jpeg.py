import numpy as np
import cv2

def jpeg_compress(img, quality):
    """
    img: numpy array (H, W, C) in [0,1]
    quality: int (1–100)
    """
    img_uint8 = (img * 255).astype(np.uint8)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', img_uint8, encode_param)
    decimg = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    return decimg.astype(np.float32) / 255.0
