import numpy as np
from tqdm import tqdm
from scipy.signal import find_peaks
from glob import glob
import torch
import mrcfile
import os

def compute_thickness_tomo(densities):
    """
    :param densities: numpy array with the clustering of the space
    :return: width mean and std
    """
    classified = np.argmax(densities, axis=0) + 1
    classified = np.where(np.isnan(densities[0]*densities[1]*densities[2]),np.nan,classified)

    change = torch.from_numpy(np.abs(classified[:-1] - classified[1:])).flatten(1).transpose(1,0)
    width = []
    for c in tqdm(change):
        x = torch.where(torch.logical_and(c!=0,torch.logical_not(torch.isnan(c))))[0]
        if len(x) == 0:
            continue
        width.append(x[1:]-x[:-1])

    width = torch.cat(width).type(torch.FloatTensor)
    width = width[torch.logical_and(width>np.percentile(width.numpy(),[10])[0],width<np.percentile(width.numpy(),[90])[0])]

    return width.mean().item(),width.std().item()

def compute_thickness(regions_path):
    """
    :param regions_path: path for the clustering of the space
    :return: array with mean and std of each tomogram
    """
    w = []
    for densitites_path in glob(f'{regions_path}/*.npy'):
        densities = np.load(densitites_path)
        w.append(compute_thickness_tomo(densities))
    return np.array(w)


def compute_alignment(classified,tangents):
    """
    :param classified: clusters for the tangents
    :param tangents: tangent values
    :return: deviation within cluster and angles between mean directions of clusters
    """
    tangents = tangents.flatten(0,2)[:,:2]
    tangents /= (tangents.norm(dim=-1,keepdim=True)+1e-3)
    classified = classified.flatten(0,2)

    means = torch.stack([tangents[classified[:,_]==1].mean(dim=0) for _ in range(3)])
    means /= means.norm(dim=1,keepdim=True)
    inter_angles = [torch.dot(means[0],means[1]),
                    torch.dot(means[0],means[2]),
                    torch.dot(means[2],means[1])]
    inter_angles = 180*torch.arccos(torch.stack(inter_angles))/np.pi
    inter_angles = inter_angles[torch.argsort(inter_angles)[:2]]

    stats = []
    for _ in range(3):
        angles = torch.multiply(tangents[classified[:,_]==1],means[_].unsqueeze(0)).sum(dim=-1)
        angles = 180*torch.arccos(angles)/np.pi
        angles = torch.remainder(angles,90)
        if len(angles) == 0:
            stats.append([torch.nan,torch.nan,torch.nan])
            return torch.nan*torch.ones((3,3)),np.nan
        angles = angles[angles<angles.quantile(0.9)]
        stats.append(torch.stack((angles.mean(),angles.std(),classified[:,_].sum()/classified.sum())))

    stats = torch.stack(stats)

    return stats, inter_angles

def compute_alignment_stats(path_clusters):
    """
    :param path_clusters: path with the clustered tangents
    :return: stats about the alignment of the tangents inside clusters
    """
    stats,angles = [],[]
    for classified_path in glob(f'{path_clusters}/*.npy'):
        classified = np.load(classified_path)
        classified = torch.from_numpy(classified).type(torch.LongTensor)
        classified = torch.nn.functional.one_hot(classified,4)[...,1:].type(torch.FloatTensor)

        tangents = mrcfile.open(classified_path.replace('clustered','tangents').replace('.npy','.mrc')).data
        tangents = torch.from_numpy(np.array(tangents,dtype=np.float32))

        x,y = compute_alignment(classified=classified,tangents=tangents)
        if torch.isnan(torch.tensor(x)).sum()>0:
            continue
        stats.append(x.numpy())
        angles.append(y.numpy())

    angles = np.mean(angles,axis=0)
    return np.array(angles),np.array(stats)


def compute_periods_tomo(densities,k=25):
    """
    :param densities: clustering of the space
    :param k: lengt of kernel to smooth the autocorrelatoin curve as denoising
    :return: stats on periodicity of the layers
    """
    densities = torch.stack(densities.chunk(4,dim=-1),dim=0)
    densities = torch.stack(densities.chunk(4,dim=-2),dim=0)
    densities = densities.flatten(0,1).numpy()
    periods,std_periods,n_peaks = [], [], []

    for d in tqdm(densities):
        periods.append([])
        std_periods.append([])
        n_peaks.append([])
        for channel_1 in range(len(d)):
            periods[-1].append([])
            std_periods[-1].append([])
            n_peaks[-1].append([])
            for channel_2 in range(len(d)):
                correlation = []
                for shift in range(10,int(d.shape[1]/2)):
                    c = np.multiply(d[channel_1,shift:],d[channel_2,:-shift])
                    c = c.flatten()
                    c = c[np.logical_not(np.isnan(c))]
                    correlation.append(c.mean())

                signal = np.array(correlation)


                kernel = np.ones(k)
                kernel /= kernel.sum()
                envelope = np.convolve(signal,kernel,mode='same')

                flattened_signal = signal / (envelope + 1e-6)

                # Run your standard autocorrelation on the flattened signal
                flat_detrended = flattened_signal - np.mean(flattened_signal)
                autocorr = np.correlate(flat_detrended, flat_detrended, mode='full')
                autocorr = autocorr[autocorr.size // 2:]

                # Find period
                peaks, _ = find_peaks(autocorr, prominence=0.15)
                peaks = peaks[peaks > 0]
                estimated_period = np.mean(peaks[1:]-peaks[:-1])
                std_period = np.std(peaks[1:]-peaks[:-1])

                periods[-1][-1].append(estimated_period)
                std_periods[-1][-1].append(std_period)
                n_peaks[-1][-1].append(len(peaks))

    periods = np.array(periods)
    std_periods = np.array(std_periods)
    n_peaks = np.array(n_peaks)

    return np.nanmean(periods,axis=0), np.nanmean(std_periods,axis=0), np.mean(n_peaks,axis=0), np.std(n_peaks,axis=0)

def compute_periods(regions_path):
    """
    :param regions_path: path with the clustering of the space
    :return:
    """

    if not os.path.exists(regions_path.replace('regions','measurements')):
        os.mkdir(regions_path.replace('regions','measurements'))

    w = [[], [], [], []]
    for densitites_path in glob(regions_path + '/*.npy'):
        if os.path.exists(densitites_path.replace('regions', 'measurements')):
            x = np.load(densitites_path.replace('regions', 'measurements'))
            w[0].append(x[0])
            w[1].append(x[1])
            w[2].append(x[2])
            w[3].append(x[3])
            continue
        densities = np.load(densitites_path)

        shape = np.shape(densities)
        densities = densities[:, :, shape[-2] // 3:2 * shape[-2] // 3, shape[-1] // 3:2 * shape[-1] // 3]
        densities = np.multiply(np.argmax(densities, axis=0) + 1,
                                np.logical_not(np.isnan(densities[0] * densities[1] * densities[2])))
        densities = torch.from_numpy(densities)
        densities = torch.nn.functional.one_hot(densities, 4).permute((3, 0, 1, 2))[1:].type(torch.FloatTensor)
        x = compute_periods_tomo(densities)
        np.save(densitites_path.replace('regions', 'measurements'), np.array(x))

        w[0].append(x[0])
        w[1].append(x[1])
        w[2].append(x[2])
        w[3].append(x[3])

    return w

def compute_autocorrelation(regions_path):
    if not os.path.exists(regions_path.replace('regions','age')):
        os.mkdir(regions_path.replace('regions','age'))
    age = []
    for density_path in glob(f'{regions_path}/*.npy'):
        age.append([])
        densities = np.load(density_path)
        shape = np.shape(densities)
        # Limiting to center third
        densities = densities[:, :, shape[-2]//3:2*shape[-2]//3, shape[-1]//3:2*shape[-1]//3]

        # Transforming into class function
        densities = densities/(np.sum(np.nan_to_num(densities),axis=0,keepdims=True)+1e-3)
        densities = (densities>0.5).astype(np.float32)

        for channel_1 in range(len(densities)):
            correlation = []
            # Computing autocorrelation as moving on height
            for shift in tqdm(range(10,int(densities.shape[1]-10))):
                c = np.multiply(densities[channel_1,shift:],
                                densities[channel_1,:-shift])
                c = c.flatten()
                c = c[np.logical_not(np.isnan(c))]
                if np.isnan(c.mean()):
                    break
                correlation.append(c.mean())

            signal = np.array(correlation)

            peaks, _ = find_peaks(signal/np.amax(signal),distance=20)
            np.save(density_path.replace('regions',
                                         'age').replace('.npy',
                                                        f'_{channel_1}.npy'),
                    signal/np.amax(signal))

            age[-1].append(1+len(peaks))
        age[-1] = np.mean(age[-1])
    return np.array(age)