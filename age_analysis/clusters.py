import mrcfile
import numpy as np
from scipy.ndimage import distance_transform_edt
from glob import glob
from utils import max_angular_separation_clustering
import os


def compute_clusters(tangents_path):
    """
    :param tangents_path: path for tangents
    :return: clusters the tangents and saves them
    """

    if not os.path.exists(tangents_path.replace('tangents','clustered')):
        os.mkdir(tangents_path.replace('tangents','clustered'))

    for tangent_path in glob(f'{tangents_path}/*.mrc'):
        if os.path.exists(tangent_path.replace('tangents',
                                             'clustered').replace('.mrc',
                                                                  '.npy')):
            continue
        tangents = mrcfile.open(tangent_path).data
        tangents = np.array(tangents,dtype=np.float32)
        # Polarity equivalency
        tangents = np.where(np.expand_dims(tangents[...,0],axis=-1)<0,-tangents,tangents)

        # Dropping boundaries for edge effects
        mask = np.array(np.linalg.norm(tangents, axis=-1) > 0,dtype=np.float32)
        distance_to_bck = np.expand_dims(distance_transform_edt(mask),axis=-1)
        tangents = np.multiply(tangents,np.array(distance_to_bck>2,dtype=np.float32))
        tangents /= (np.linalg.norm(tangents,axis=-1,keepdims=True)+1e-2)

        gen_1, gen_2, normal = np.array([0,0,1]),np.array([0,1,0]),np.array([1,0,0])

        new_basis_1 = np.sum(np.multiply(tangents,np.reshape(gen_1,(1,1,1,3))),axis=-1)
        new_basis_2 = np.sum(np.multiply(tangents,np.reshape(gen_2,(1,1,1,3))),axis=-1)
        new_basis_3 = np.sum(np.multiply(tangents,np.reshape(normal,(1,1,1,3))),axis=-1)
        tangents_b = np.stack((new_basis_1,new_basis_2),axis=-1)
        tangents_b = np.where(np.expand_dims(tangents_b[...,0]<0,axis=-1),-tangents_b,tangents_b)
        tangents_b /= (np.linalg.norm(tangents_b,axis=-1,keepdims=True)+1e-2)
        filaments = np.stack(np.where(np.linalg.norm(tangents_b, axis=-1) > 0))

        fil_tangents = tangents_b[filaments[0],filaments[1],filaments[2]]

        for nc in [3]:
            # Run the maximum angular separation clustering
            labels, centers = max_angular_separation_clustering(fil_tangents, n_clusters=nc)
            clustered = np.zeros_like(tangents_b[...,0])
            clustered[filaments[0],filaments[1],filaments[2]] = labels +1
            np.save(tangent_path.replace('tangents',
                                         'clustered').replace('.mrc',
                                                              '.npy'), clustered)