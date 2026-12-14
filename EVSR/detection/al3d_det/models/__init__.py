from collections import namedtuple

import numpy as np
import torch
import kornia
def build_network(model_cfg, num_class, dataset):
    if model_cfg.NAME != 'CenterPointSelectiveReuse':
        raise KeyError(f"unsupported detector: {model_cfg.NAME}")
    from .centerpoint_selective_reuse import CenterPointSelectiveReuse
    if hasattr(dataset,'dataset_cfg') and model_cfg.get('MODEL_VERSION')=='evsrr_revision_v2':
        event_only=model_cfg.SELECTIVE_REUSE.ADMISSION_MODE=='event_only' and not model_cfg.SELECTIVE_REUSE.get('LEGACY_EVENT_ONLY_AUXILIARY_TRAINING',False)
        if (dataset.dataset_cfg.get('INPUT_MODE')=='event_only') != event_only:
            raise ValueError('model and Dataset event-only input contracts differ')
    model = CenterPointSelectiveReuse(
        model_cfg=model_cfg,
        num_class=num_class,
        dataset=dataset
    )
    if hasattr(dataset,'dataset_cfg'):
        fields=('INPUT_MODE','HISTORICAL_DEPTH_SOURCE','PRIOR_CACHE_VERSION','EVENT_CACHE_VERSION','IMAGE_COLOR_ORDER')
        model.input_contract={k:dataset.dataset_cfg.get(k) for k in fields}
    return model

def load_data_to_gpu(batch_dict):
    for key, val in batch_dict.items():
        if key in ['frame_id', 'sequence_name', 'pose', 'tta_ops', 'aug_matrix_inv','db_flag', 'frame_id', 'metadata', 'calib', 'sequence_name', 'right_event_paths']:
            continue
        elif key in ['images', 'extrinsic', 'intrinsic']:
            temp = {}
            for cam in val.keys():
                temp[cam] = torch.from_numpy(val[cam]).float().cuda().contiguous()
            batch_dict[key] = temp
        elif key in ['image_shape']:
            temp = {}
            for cam in val.keys():
                temp[cam] = torch.from_numpy(val[cam]).int().cuda()
            batch_dict[key] = temp
        elif key == 'gt_boxes':
            batch_dict[key] = [boxes.float().cuda() for boxes in val]
        elif isinstance(val, np.ndarray):
            batch_dict[key] = torch.from_numpy(val).float().cuda()
        else:
            continue
            
def load_data_to_gpukitti(batch_dict):
    for key, val in batch_dict.items():
        if not isinstance(val, np.ndarray):
            continue
        elif key in ['frame_id', 'metadata', 'calib', 'pose', 'tta_ops', 'aug_matrix_inv','db_flag', 'frame_id', 'metadata', 'calib', 'sequence_name']:
            continue
        elif key in ['images']:
            batch_dict[key] = kornia.image_to_tensor(val).float().cuda().contiguous()
        elif key in ['image_shape']:
            batch_dict[key] = torch.from_numpy(val).int().cuda()
        elif isinstance(val, np.ndarray):
            batch_dict[key] = torch.from_numpy(val).float().cuda()
        else:
            continue
def model_fn_decorator():
    ModelReturn = namedtuple('ModelReturn', ['loss', 'tb_dict', 'disp_dict'])

    def model_func(model, batch_dict):
        if 'calib' in batch_dict.keys():
            load_data_to_gpukitti(batch_dict)
        else:
            load_data_to_gpu(batch_dict)
        ret_dict, tb_dict, disp_dict = model(batch_dict)

        loss = ret_dict['loss'].mean()
        if hasattr(model, 'update_global_step'):
            model.update_global_step()
        else:
            model.module.update_global_step()

        return ModelReturn(loss, tb_dict, disp_dict)

    return model_func
