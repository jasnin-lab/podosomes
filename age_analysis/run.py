import os.path

from tangents import compute_tangents
from clusters import compute_clusters
from extending_regions import extend_regions
from filament_mode_as_regions import compute_as_regions
from layers_measurements import compute_thickness, compute_alignment_stats, compute_periods, compute_autocorrelation
import sys

path = sys.argv[1]

compute_tangents(os.path.join(path,'segmentations'))
compute_clusters(os.path.join(path,'tangents'))
extend_regions(os.path.join(path,'clustered'))
compute_as_regions(os.path.join(path,'segmentations'))

thickness = compute_thickness(os.path.join(path,'regions'))
alignment_angles, alignment_stats = compute_alignment_stats(os.path.join(path,'regions'))
period_stats = compute_periods(os.path.join(path,'regions'))
ages = compute_autocorrelation(os.path.join(path,'regions'))