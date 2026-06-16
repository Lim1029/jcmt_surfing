import pandas as pd
from regions import RectangleSkyRegion
from astropy.coordinates import SkyCoord
import astropy.units as u
from spectral_cube import SpectralCube
from astroquery.vizier import Vizier
from regions import PixCoord
import matplotlib.pyplot as plt
plt.style.use('./codes/astro.mplstyle')
from codes.utils.cube_moment import mom0_sigma_channel_mask
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

file_path_70um = '/home/mingkang/serpenssouth/260526/runs/results/+sources/+catalogs/protostellar_run/serpenssouth.s.sources.ok.cat'
file_path = '/home/mingkang/serpenssouth/260526/runs/results/+sources/+catalogs/serpenssouth.s.sources.ok.cat'

table = pd.read_csv(file_path, sep=r'\s+', comment='!', skipinitialspace=True, index_col='NO')

# breakpoint()

# get cube
# cube = SpectralCube.read('carta/JCMT/Surfing/SerpensSouth/C18O_Serpens_South_mosaic.fit')
# wcs = cube.wcs.celestial
# mom0 = mom0_sigma_channel_mask(cube, [3,8], 3)
# jcmt_beam = 21.3 # arcsec (from proposal)

fov = RectangleSkyRegion(center=SkyCoord('18h30m3.2s -2d0m0s', frame='icrs'),
                         width=28.5 * u.arcmin,
                         height=18.5 * u.arcmin,
                         angle=84 * u.deg)

# get image
image = fits.getdata('/home/mingkang/serpenssouth/images/image_255.fits')
header = fits.getheader('/home/mingkang/serpenssouth/images/image_255.fits')
wcs = WCS(header)

########## sources filtering and classification for starless run ##########

# compute snr for fxt (total flux)
table['FXT_SNR01'] = table['FXT_BST01']/table['FXT_ERR01']
table['FXT_SNR02'] = table['FXT_BST02']/table['FXT_ERR02']
table['FXT_SNR03'] = table['FXT_BST03']/table['FXT_ERR03']
table['FXT_SNR04'] = table['FXT_BST04']/table['FXT_ERR04']
table['FXT_SNR05'] = table['FXT_BST05']/table['FXT_ERR05']
table['FXT_SNR06'] = table['FXT_BST06']/table['FXT_ERR06']

table_filtered = table[(table['SIGNM04']>5) & (table['SIGN']>10) & (table['GOOD']>=1)]
signm_cols = ['SIGNM02', 'SIGNM03', 'SIGNM05', 'SIGNM06']
mask = (table_filtered[signm_cols] > 5).sum(axis=1) >= 2
table_filtered2 = table_filtered[mask]
snr_cols = ['FXT_SNR02','FXT_SNR03','FXT_SNR05','FXT_SNR06']
mask2 = (table_filtered2[snr_cols] > 1).sum(axis=1) >= 1
table_filtered2 = table_filtered2[mask2]

########### sources filtering and classification for 70 micron set (protostellar run) ##########
table_70um = pd.read_csv(file_path_70um, sep=r'\s+', comment='!', skipinitialspace=True, index_col='NO')
table_70um_filtered = table[(table['SIGNM01']>5) & 
							(table['SIGN']>10) & 
							(table['GOOD']>=1) & 
							(table['FXP_BST01']>0) & 
							(table['FXT_BST01']>0) & 
							(table['SCALE01']<(2*8.4)) & 
							(table['AFWHM01']/table['BFWHM01']<1.3) &
							(table['FXT_BST01']/table['FXT_ERR01']>1.5)
							]

# convert wcs coordinate to image physical coordinate
skycoords_core = SkyCoord(
    table_filtered2["WCS_ACOOR"],
    table_filtered2["WCS_DCOOR"],
    frame="icrs",
    unit=(u.deg, u.deg),
)

x_core, y_core = wcs.world_to_pixel(skycoords_core)
table_filtered2['x'] = x_core
table_filtered2['y'] = y_core

skycoords_70um = SkyCoord(
    table_70um_filtered["WCS_ACOOR"],
    table_70um_filtered["WCS_DCOOR"],
    frame="icrs",
    unit=(u.deg, u.deg),
)

x_70um, y_70um = wcs.world_to_pixel(skycoords_70um)
table_70um_filtered['x'] = x_70um
table_70um_filtered['y'] = y_70um

# calculate Bonnor-Ebert mass ratio to differentiate prestellar from starless
prestellar = table_filtered2[table_filtered2['SCALE04']<=2]
starless = table_filtered2[table_filtered2['SCALE04']>2]

fig = plt.figure()
ax = fig.add_subplot(111, projection=wcs)
vmin,vmax = np.nanpercentile(image, 10), np.nanpercentile(image,99)
im = ax.imshow(image, origin='lower', cmap='binary_r', vmin=vmin, vmax=vmax)
fov.to_pixel(wcs).plot(ax=ax, edgecolor='red')
ax.scatter(prestellar['x'],prestellar['y'], color='green', edgecolors='white', s=10, label=r'prestellar')
ax.scatter(starless['x'],starless['y'], color='red', edgecolors='white', s=10, label=r'starless')
ax.scatter(table_70um_filtered['x'],table_70um_filtered['y'], color='blue', edgecolors='white', s=10, label=r'protostellar')
plt.colorbar(im, ax=ax)

ax.legend(loc=(-0.5,0.2))
ax.set_title(r'Serpens South (self-run)') 
ax.set_xlabel('RA')
ax.set_ylabel('Dec')
ax.tick_params(axis='both', which='both', colors='white',labelcolor='black') 


plt.savefig('./reports/serpenssouth_selfrun.pdf',dpi=150,bbox_inches='tight', pad_inches=0)
plt.show()

# breakpoint()
