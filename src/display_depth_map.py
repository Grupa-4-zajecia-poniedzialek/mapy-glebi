import matplotlib.pyplot as plt
import cv2
import numpy as np

path_file_depth_map = r"C:/mapy_glebi/NDE-main/depth_map.tif"
depth_map = cv2.imread(path_file_depth_map, cv2.IMREAD_UNCHANGED)

plt.imshow(depth_map, cmap='turbo', interpolation='nearest')
plt.colorbar(label='depth [m]')
plt.title('depth map')
plt.axis('off')
plt.clim(0.75, np.max(depth_map))
plt.show()
