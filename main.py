import cv2
import numpy as np
from matplotlib import pyplot as plt

# 1. Rasmni yuklash (Gray - kulrang formatda)
image = cv2.imread('bad.jpg', cv2.IMREAD_GRAYSCALE)

# 2. Tasvirni blur qilish (yorug‘lik gradientini olish uchun)
blur = cv2.GaussianBlur(image, (55, 55), 0)

# 3. Teskari (inverted) yondashuv: Asl - Blur
normalized = cv2.divide(image, blur, scale=255)

# 4. Natijani saqlash (ixtiyoriy)
cv2.imwrite('normalized_output.png', normalized)

# 5. Ko‘rsatish (matplotlib orqali)
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Asl rasm")
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Normallashtirilgan tasvir")
plt.imshow(normalized, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
