import cv2
import numpy as np

image = np.zeros((500, 700, 3), dtype=np.uint8)

# Gradient background
for y in range(500):
    image[y, :] = (180 + y // 10, 190 + y // 10, 200)

# Draw particles with different shades
for i in range(35):
    x = np.random.randint(30, 670)
    y = np.random.randint(30, 470)
    radius = np.random.randint(10, 25)
    shade = np.random.randint(30, 120)

    cv2.circle(image, (x, y), radius,
               (shade, shade + 20, shade + 40), -1)

cv2.imwrite("images/particles.png", image)

print("New coloured image created!")