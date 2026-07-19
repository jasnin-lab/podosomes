import numpy as np
import torch
from glob import glob
import os
import nibabel as nib
from scipy.spatial import ConvexHull, Delaunay

def extend_regions(clusters_path,h=3,w=21):
    """
    :param clusters_path: path for clusters based on tangents
    :param h: height of convolutional kernel
    :param w: width of convolutional kernel
    :return: extends the clusters beyond the filaments and into the rest of the convex hull containing the
    segmentations
    """
    if not os.path.exists(clusters_path.replace('clustered','regions')):
        os.mkdir(clusters_path.replace('clustered','regions'))

    for path in glob(f'{clusters_path}/*.npy'):
        if os.path.exists(path.replace('clustered','regions')):
            continue

        mask_file = nib.load(path.replace('clustered', 'segmentations').replace('.npy', '.nii.gz'))
        mask_data = np.transpose(mask_file.get_fdata(), [2, 1, 0])
        mask_data[:150] = 0

        # 3. Extract positions of the point cloud, compute the 3D Convex Hull and
        # its structural Delaunay triangulation
        points = np.stack(np.where(mask_data > 0), axis=-1)
        hull = ConvexHull(points)
        hull_vertices = points[hull.vertices]
        hull_delaunay = Delaunay(hull_vertices)

        # 4. Create a 3D coordinate grid
        grid_shape = mask_data.shape
        z_indices, y_indices, x_indices = np.indices(grid_shape)

        voxel_coords = np.column_stack((
            z_indices.ravel(),
            y_indices.ravel(),
            x_indices.ravel()
        ))

        # Find voxels located inside the 3D hull mesh
        hull_mask_flattened = hull_delaunay.find_simplex(voxel_coords) >= 0

        # Reshape back into the original 3D spatial grid volume
        hull_mask = hull_mask_flattened.reshape(grid_shape).astype(np.uint8)

        filaments = np.load(path)
        filaments = torch.from_numpy(filaments).type(torch.LongTensor)
        labels = filaments.unique()
        labels = [_ for _ in labels if _ != 0]
        filaments = torch.nn.functional.one_hot(filaments,int(filaments.amax().item()+1)).permute((3,0,1,2))[1:].to('cuda')

        # Apply the 3D convolution multiply time to smoothly extend the filament orientation into
        # regions in the tomogram
        kernel = torch.ones((1,1,h,w,w)).to('cuda')
        kernel /= kernel.sum()
        filaments = filaments.unsqueeze(0)
        densities = []
        for cl in range(len(labels)):
            d = filaments[:,cl].clone().unsqueeze(0).type(torch.float32)
            d = torch.nn.functional.conv3d(d,kernel,padding='same')
            densities.append(d.clone()[:, 0])

        for _ in range(5):
            for cl in range(len(labels)):
                d = densities[cl].clone().unsqueeze(0).type(torch.float32)
                d = torch.nn.functional.conv3d(d,kernel,padding='same')
                densities[cl] = d.clone()[:, 0]

        densities = torch.stack(densities)[:,0]
        densities = torch.clamp(densities,1e-3,1)
        densities /= torch.sum(densities,dim=0,keepdim=True)
        densities = densities.detach().cpu().numpy()
        densities = np.where(hull_mask==1,densities,np.nan)

        np.save(path.replace('clustered','regions'), densities)