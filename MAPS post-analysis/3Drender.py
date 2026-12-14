# use the env: IMARIS (which is inclusive of napari)
# Usage:
# conda activate IMARIS
# pythoon "D:\Zhengyang\For MAPS\3Drender.py"
# viewer.camera.angles,viewer.camera.zoom,viewer.camera.center
# This need to be added in the codes after adjusting the angle.
# screen shot: viewer.screenshot(r"",scale=3)

import numpy as np
import tifffile as tiff
import napari
from napari.utils.colormaps import DirectLabelColormap
from skimage.color import color_dict

STACK = r"D:\Zhengyang\For MAPS\20260723_Shuwen\2026-10-27\localization\stacks\a39_2_3ch.tif"  #  figure path
# You can only open figures in "stacks" path using this script

VOXEL = np.array([0.2479,0.1005,0.1005]) # zyx, in um, in the figure
EXPANSION = 14.8

scale = VOXEL/EXPANSION

CROP = (slice(None), slice(None), slice(None))

stack = tiff.imread(STACK) #zcyx, c=3 or 4: NHS, MAPS mask, antibody cluster (assigned, unassigned)
print(stack.shape) # {100,4,2046,2048}

nhs = stack[:,0][CROP]
mask = stack[:,1][CROP]
ab = stack[:,2][CROP]

#      YOU ONLY NEED TO ADJUST PARAMETERS ABOVE
# _____________________________________________________________________________________________________________________

if stack.shape[1] > 3:   # if the figure just has 3 channels:NHS,MAPS mask,antibody, then it also work
    ab_un = stack[:, 3][CROP]

nhs_mito = nhs.copy()
nhs_mito[mask==0] = 0

viewer = napari.Viewer()
viewer.add_image(nhs,name='nhs',colormap='gray',rendering="attenuated_mip",scale=scale,units="um",visible=False)
viewer.add_image(nhs_mito,name='nhs_mito',colormap='gray',rendering="mip",scale=scale,units="um",visible=True)

compartments = [(1,"IMS","#3C78D8",0.35),
                (2,"CRISTAE","#E05AA5",1.0),
                (3,"MATRIX","#4CB848",1.0),
                (4,"AMBIGUOUS","#F1C232",1.0)]
for value, name, color, opacity in compartments:
    colors = DirectLabelColormap(color_dict={None:"transparent",0:"transparent",1:color})
    viewer.add_labels((mask==value).astype(np.uint8),name=name,colormap=colors,opacity=opacity,scale=scale,units="um",visible=False)

viewer.add_image(ab, name="antibody", colormap="cyan", blending="additive",rendering="mip", scale=scale, units="um", visible=False)
viewer.add_image(ab_un, name="antibody (unassigned)", colormap="magenta", blending="additive",rendering="mip", scale=scale, units="um", visible=False)

viewer.dims.axis_labels = ("z", "y", "x")
viewer.dims.ndisplay=3
viewer.scale_bar.visible=True
# viewer.scale_bar.units="um"
viewer.update_console(locals()) # variables available in napari console
napari.run()


#gui qt
#run "D:/Zhengyang/For MAPS/3Drender.py

#After running the codes:
# viewer.axes.visible=True (open the axes)