import numpy as np
import nibabel as nib
import os
import mrcfile


def compute_as_regions(path):
    """
    :param path: segmentation path
    :return: saves the mapping of the smoothed clusters as regions onto the filaments.
    each cluster will be saved as its own file
    """
    if not os.path.exists(path.replace('segmentations','clustered_regions')):
        os.mkdir(path.replace('segmentations','clustered_regions'))

    if not os.path.exists(path.replace('segmentations','clustered_regions_mrc')):
        os.mkdir(path.replace('segmentations','clustered_regions_mrc'))

    for tomo in os.listdir(path):
        if '.nii.gz' not in tomo:
            continue

        seg = nib.load(os.path.join(path,tomo))
        segmentations = seg.get_fdata()
        segmentations = np.transpose(segmentations,axes=[2,1,0])

        densities = np.load(os.path.join(path.replace('segmentations','regions'),
                                      tomo.replace('.nii.gz','.npy')))

        classified = np.argmax(densities, axis=0) + 1
        classified = np.where(np.isnan(densities[0] * densities[1] * densities[2]), 0, classified)

        for mode in range(1,4):
            img = nib.Nifti1Image(np.transpose(np.multiply(classified==mode, segmentations).astype(np.uint8),axes=[2,1,0]),
                                  seg.affine)
            nib.save(img,
                     os.path.join(path.replace('segmentations','clustered_regions'),
                                 tomo.replace('.nii.gz',f'_{mode}.nii.gz'))
                    )


            mrcfile.write(os.path.join(path.replace('segmentations', 'clustered_regions_mrc'),
                                       tomo.replace('.nii.gz', f'_{mode}.mrc')),
                          np.multiply(classified==mode, segmentations).astype(np.uint8),
                          voxel_size=10,
                          overwrite=True
                          )