"""Provenance and per-query evidence for the semantic-threshold experiment."""
import csv
import hashlib
import json
from pathlib import Path


def operator_source_hashes():
    root = Path(__file__).resolve().parents[1]
    files = [
        'models/centerpoint_selective_reuse.py',
        'models/modules/selective_reuse/forward_splat.py',
        'models/modules/selective_reuse/historical_semantic_painting.py',
        'models/modules/selective_reuse/gated_geometry_prior.py',
        'models/modules/selective_reuse/prior_recovery_selection.py',
    ]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


class SemanticReliabilityWriter:
    """Called only after successful forward; no extra detector/flow execution."""

    def __init__(self, path, threshold, record_kind='successful_model_forward'):
        self.handle = Path(path).open('x', newline='')
        self.writer = None
        self.threshold = float(threshold)
        self.record_kind = record_kind

    def write(self, batch_dict):
        for step, state in sorted(batch_dict['selective_reuse'].items()):
            for index, identities in enumerate(batch_dict['temporal_audit']):
                identity = identities[step]
                semantic = state['semantic_prior']
                pixel = semantic['semantic_reliability'][index, 0].detach().cpu()
                feature = semantic['semantic_reliability_feat'][index, 0].detach().cpu()
                sem = semantic['m_sem'][index, 0].detach().cpu()
                geo = state['geometry_prior']['m_gate'][index, 0].detach().cpu()
                joint = state['selection']['m_adm'][index, 0].detach().cpu()
                # Fixed experimental reference, not a second model threshold.
                reference_sem = feature >= 0.50
                reference_joint = reference_sem & geo
                pixel_mid = int(((pixel > 0) & (pixel < 1)).sum().item())
                feature_mid = int(((feature > 0) & (feature < 1)).sum().item())
                count = feature.numel()
                row = {
                    'record_kind': self.record_kind,
                    'threshold': self.threshold,
                    'sequence_id': identity['sequence_id'],
                    'query_timestamp': int(identity['query_timestamp']),
                    'reference_timestamp': int(identity['reference_timestamp']),
                    'gt_sha256': identity['gt_sha256'],
                    'input_identity_sha256': hashlib.sha256(json.dumps(
                        identity, sort_keys=True, separators=(',', ':')
                    ).encode()).hexdigest(),
                    'pixel_count': pixel.numel(),
                    'pixel_min': pixel.min().item(), 'pixel_max': pixel.max().item(),
                    'pixel_intermediate_count': pixel_mid,
                    'pixel_intermediate_fraction': pixel_mid / pixel.numel(),
                    'feature_count': count,
                    'feature_min': feature.min().item(), 'feature_max': feature.max().item(),
                    'feature_intermediate_count': feature_mid,
                    'feature_intermediate_fraction': feature_mid / count,
                    'semantic_count': int(sem.sum().item()),
                    'geometry_count': int(geo.sum().item()),
                    'joint_count': int(joint.sum().item()),
                    'semantic_rate': sem.float().mean().item(),
                    'joint_rate': joint.float().mean().item(),
                    'changed_semantic_vs_050': int((sem != reference_sem).sum().item()),
                    'changed_joint_vs_050': int((joint != reference_joint).sum().item()),
                    'feature_reliability_sha256': tensor_hash(feature),
                    'geometry_sha256': tensor_hash(geo),
                }
                if self.writer is None:
                    self.writer = csv.DictWriter(self.handle, fieldnames=list(row))
                    self.writer.writeheader()
                self.writer.writerow(row)
        self.handle.flush()

    def close(self):
        self.handle.close()
