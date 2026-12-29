# Lab 3 - Inspecting a depth map (section 3.4 of the Lab 3 instructions)
# Python version of the two MATLAB lines, for your own computer.
# A window opens: choose one of your .tif files in UserData/depthmaps.
#
# The depth maps are 16-bit float TIFF files. OpenCV and Pillow cannot read
# this format, so the tifffile package is used (pip install tifffile).

import tifffile
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

# Choose the file
root = Tk(); root.withdraw(); root.attributes('-topmost', True)   # no empty window, the file window opens on top
path = filedialog.askopenfilename(filetypes=[('TIFF', '*.tif *.tiff')])
root.destroy()

# Show the depth map in false color
depth = tifffile.imread(path).astype('float32')
plt.imshow(depth)
plt.colorbar()
plt.show()
