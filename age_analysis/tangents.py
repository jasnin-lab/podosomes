import mrcfile
import numpy as np
from tqdm import tqdm
import os
import torch
from scipy.ndimage import distance_transform_edt
from utils import get_all_files
import nibabel as nib


def compute_tangents(path):
    """
    :param path: path to segmentations
    :return: saves tangents
    """
    all_tomos = get_all_files(path,file_types=['.nii.gz'])

    if not os.path.exists(path.replace('segmentations', 'tangents')):
        os.mkdir(path.replace('segmentations', 'tangents'))

    for num_tomo,mask_path in enumerate(all_tomos):
        if os.path.exists(mask_path.replace('segmentations','tangents').replace('.nii.gz','.mrc')):
            continue

        voxel_size = 10
        mask = nib.load(mask_path)
        mask = mask.get_fdata()
        mask = np.transpose(mask, (2, 1, 0))

        distance_to_bck = distance_transform_edt(mask)

        dx = dy = dz = 1.0
        dfdx, dfdy, dfdz = np.gradient(distance_to_bck, dx, dy, dz)

        # Second derivatives
        fxx, fxy, fxz = np.gradient(dfdx, dx, dy, dz)
        fyx, fyy, fyz = np.gradient(dfdy, dx, dy, dz)
        fzx, fzy, fzz = np.gradient(dfdz, dx, dy, dz)

        # Arangement of the Hessian matrix
        hessian = np.array([[fxx,fxy,fxz],
                            [fyx,fyy,fyz],
                            [fzx,fzy,fzz]])
        hessian = np.transpose(hessian,axes=(2,3,4,0,1))
        hessian = torch.tensor(hessian)

        sh = torch.zeros((mask.shape + (3,)))
        for h in tqdm(range(len(hessian))):
            layer = hessian[h].clone().flatten(0,1)
            dl = torch.tensor(distance_to_bck[h]).flatten(0,1)
            shl = []
            for l_,l in enumerate(layer):
                if dl[l_] == 0:
                    shl.append(torch.zeros(3))
                    continue

                eigenvalues, eigenvectors = torch.linalg.eig(l)
                # Convert eigenvalues to real if they are complex
                eigenvalues = eigenvalues.real
                eigenvectors = eigenvectors.real
                # Find index of smallest eigenvalue
                min_index = torch.argmin(eigenvalues)

                # Get corresponding eigenvector
                shl.append(eigenvectors[:, min_index])
            sh[h] = torch.stack(shl).reshape(sh[h].shape)

        mrcfile.write(mask_path.replace('segmentations','tangents').replace('.nii.gz','.mrc'),
                      sh.numpy(),
                      overwrite=True,
                      voxel_size=voxel_size)
