# To read .ims files
import numpy as np
from imaris_ims_file_reader.ims import ims
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

figure_path = "D:\Zhengyang\For MAPS\From Yuan\Data for Sam lab\dsDNA_GRASF1_4.ims"
figure = ims(figure_path)

print("Figure shape:",figure.shape)#tczyx
#czyx
num_slice = figure.shape[2]


fig, ax = plt.subplots(figsize=(10,10))
plt.subplots_adjust(bottom= 0.1)
ims_display = ax.imshow(figure[0,2,0,:,:],cmap="plasma")
ax.axis("off")
ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])
z_slider = Slider(
    ax=ax_slider,
    label="Z Slice ",
    valmin=0,
    valmax=num_slice - 1,
    valinit=0,
    valfmt="%0.0f"
)
def update(val):
    slice_idx = int(z_slider.val)
    # Reads directly from disk on-the-fly to keep memory usage low
    ims_display.set_data(figure[0, 0, slice_idx, :, :])
    ax.set_title(f"Slice index {slice_idx}/{num_slice - 1}")
    fig.canvas.draw_idle()

z_slider.on_changed(update)
plt.show()

