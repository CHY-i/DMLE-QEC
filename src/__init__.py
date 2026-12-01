from .utils import (
    get_error_rates,
    get_weights,
    update_dem,
    subsamples,
    rep_cir,
    PCM,
    rep_dem,
    subsample_d3_pcms,
    broadcast_dem,
    generate_compactified_pcm_from_seperated_dem,
    # patchwise (subsample) estimation
    DetectorCoordinateProxy,
    build_broadcast_source_coordinates,
    crop_dem_by_detector_coordinates,
    crop_detection_events,
    crop_detector_coordinates,
    detector_layer_counts,
    extract_broadcast_source_dem,
    parse_dem_coordinates_and_errors,
    subsample_d3_pcms_from_circuit,
    subsample_d5_pcms,
    subsample_d5_pcms_from_circuit,
)
from .model import PlanarNet, TensorNetwork, GroupTN, MatchingNet
from .g2dem import (
    GateNoiseToDEM,
    ParamSharing,
    build_d3r3_surface_code_circuit,
    build_repetition_circuit,
    build_surface_code_circuit,
    compile_circuit,
)

try:
    from .decoder import Planar, MWPM, MWPM_dem, MWPM_graph, BeliefMatching_dem, TensorNetworkDecoder
except ImportError:  # optional: pymatching, etc.
    Planar = MWPM = MWPM_dem = MWPM_graph = BeliefMatching_dem = TensorNetworkDecoder = None
