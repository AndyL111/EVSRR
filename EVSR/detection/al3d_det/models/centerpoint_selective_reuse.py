import torch
import torch.nn as nn

from al3d_utils.ops.iou3d_nms import iou3d_nms_utils
from al3d_det.models import image_modules as img_modules
from al3d_det.models.modules import dense_heads
from al3d_det.models.modules.event_lss import EventLSS
from al3d_det.models.modules.selective_reuse import (
    CrossViewConsistencyLoss,
    EventRecoveryHead,
    NaiveLSSPrediction,
    EventVerifiedCorrespondence,
    GatedGeometryPrior,
    HistoricalImagePropagation,
    HistoricalSemanticPainting,
    PriorRecoverySelection,
    ReliabilitySparseCrossAttention,
    ReliableAnchorRecoveryLoss,
    bilinear_forward_splat,
)


class CenterPointSelectiveReuse(nn.Module):
    """EVSRR with joint admission and query-aligned historical RGB.

    Full recovery executes the right branch only during training. Left/right
    recovery shares the event backbone and recovery head.
    Current/propagated events share EventLSS; RGB has a separate context lift
    with the same physical grid and final depth distribution.
    """

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__()
        self.model_cfg = model_cfg
        self.model_version = str(model_cfg.get('MODEL_VERSION', 'legacy_v1'))
        self.class_names = dataset.class_names
        self.register_buffer("global_step", torch.zeros(1, dtype=torch.long))
        cfg = model_cfg.SELECTIVE_REUSE
        self.admission_mode = str(cfg.ADMISSION_MODE)
        self.use_rscma = bool(cfg.USE_RSCMA)
        self.recovery_mode = str(cfg.RECOVERY_MODE)
        if self.admission_mode not in ("event_only", "direct", "independent", "joint"):
            raise ValueError("unknown ADMISSION_MODE")
        if self.recovery_mode not in ("full", "guided", "naive"):
            raise ValueError("unknown RECOVERY_MODE")
        if self.admission_mode == "event_only" and self.use_rscma:
            raise ValueError("Event-only cannot use historical R-SCMA")
        self.semantic_gating = bool(cfg.USE_SEMANTIC_GATING) and self.admission_mode != "direct"
        self.geometry_gating = bool(cfg.USE_GEOMETRIC_GATING) and self.admission_mode != "direct"
        auxiliary_event_only = bool(cfg.get('LEGACY_EVENT_ONLY_AUXILIARY_TRAINING', False))
        allow_auxiliary = self.admission_mode != 'event_only' or auxiliary_event_only
        self.use_history_supervision = self.recovery_mode in ("guided", "full") and allow_auxiliary
        self.use_stereo = self.recovery_mode == "full" and allow_auxiliary
        self.depth_prediction_only = bool(cfg.get('DEPTH_PREDICTION_ONLY', False))

        self.event_backbone = img_modules.__all__[model_cfg.EVENT_BACKBONE.NAME](model_cfg=model_cfg.EVENT_BACKBONE)
        self.remove_unused_fpn_heads(self.event_backbone)
        if self.use_rscma:
            self.image_backbone = img_modules.__all__[model_cfg.IMAGE_BACKBONE.NAME](model_cfg=model_cfg.IMAGE_BACKBONE)
            self.remove_unused_fpn_heads(self.image_backbone)
        event_channels = int(cfg.EVENT_FEATURE_CHANNELS)
        image_channels = int(cfg.IMAGE_FEATURE_CHANNELS)
        bev_channels = int(cfg.BEV_CHANNELS)
        self.event_lss = EventLSS(model_cfg.LSS, event_channels, bev_channels)
        if self.use_rscma:
            self.image_lss = EventLSS(model_cfg.LSS, event_channels, bev_channels)
        if self.use_rscma:
            self.image_feature_proj = nn.Identity() if image_channels == event_channels else nn.Conv2d(
                image_channels, event_channels, 1, bias=False
            )
        self.semantic_feature_proj = nn.Sequential(
            nn.Conv2d(int(cfg.NUM_SEM_CLASSES), event_channels, 1, bias=False),
            nn.BatchNorm2d(event_channels),
            nn.ReLU(inplace=True),
        )

        rec_cfg = model_cfg.RECOVERY_HEAD
        if self.recovery_mode == "naive":
            self.naive_head = NaiveLSSPrediction(
                event_channels, self.event_lss.D, event_channels, int(cfg.NUM_SEM_CLASSES)
            )
        else:
            self.recovery_head = EventRecoveryHead(
                in_channels=event_channels,
                hidden_channels=int(rec_cfg.HIDDEN_CHANNELS),
                num_sem_classes=int(cfg.NUM_SEM_CLASSES),
                depth_bins=self.event_lss.D,
                num_convs=int(rec_cfg.NUM_CONVS),
                dropout=float(rec_cfg.DROPOUT),
            )
        self.correspondence = EventVerifiedCorrespondence(eps=float(cfg.FLOW_CONSISTENCY_EPS))
        self.semantic_painting = HistoricalSemanticPainting(
            num_classes=int(cfg.NUM_SEM_CLASSES),
            semantic_reliability_threshold=float(cfg.SEMANTIC_RELIABILITY_THRESH),
            # Always retain real reliability for auxiliary targets. Ablation
            # selection uses a separate direct candidate below.
            use_reliability=True,
        )
        self.image_propagation = HistoricalImagePropagation()
        self.geometry_prior = GatedGeometryPrior(
            dbound=self.event_lss.dbound,
            coverage_thresh=float(cfg.DEPTH_COVERAGE_THRESH),
            lambda_geo=float(cfg.GEO_PRIOR_LAMBDA),
            local_sigma=float(cfg.get('GEO_SIGMA', cfg.get('GEO_LOCAL_SIGMA', 1.0))),
            verify_geometry=True,
            local_radius=int(cfg.get('GEO_LOCAL_RADIUS', 3)),
            truncate=bool(cfg.get('GEO_TEMPLATE_TRUNCATION', False)),
        )
        self.selection = PriorRecoverySelection(foreground_classes=(1, 2), admission_mode=self.admission_mode)
        self.recovery_loss = ReliableAnchorRecoveryLoss(
            depth_sigma=float(cfg.DEPTH_REC_SIGMA), depth_radius=int(cfg.DEPTH_REC_RADIUS)
        )
        self.stereo_loss = CrossViewConsistencyLoss(dbound=self.event_lss.dbound)
        if self.use_rscma:
            self.rs_cma = ReliabilitySparseCrossAttention(
                event_channels=bev_channels,
                image_channels=bev_channels,
                hidden_channels=int(cfg.FUSION_HIDDEN_CHANNELS),
                num_heads=int(cfg.ATTENTION_NUM_HEADS),
                local_window=int(cfg.ATTENTION_LOCAL_WINDOW),
                tau_act=float(cfg.EVENT_ACT_THRESH),
                alpha=float(cfg.RELIABILITY_ALPHA),
                delta=float(cfg.RELIABILITY_DELTA),
            )
        self.loss_weights = {
            "sem_rec": float(cfg.SEM_REC_LOSS_WEIGHT),
            "dep_rec": float(cfg.DEP_REC_LOSS_WEIGHT),
            "sem_st": float(cfg.SEM_ST_LOSS_WEIGHT),
            "dep_st": float(cfg.DEP_ST_LOSS_WEIGHT),
        }
        self.dense_head = dense_heads.__all__[model_cfg.DENSE_HEAD.NAME](
            model_cfg=model_cfg.DENSE_HEAD,
            input_channels=bev_channels,
            num_class=num_class if not model_cfg.DENSE_HEAD.CLASS_AGNOSTIC else 1,
            class_names=self.class_names,
            grid_size=dataset.grid_size,
            voxel_size=dataset.voxel_size,
            point_cloud_range=dataset.point_cloud_range,
            predict_boxes_when_training=False,
        )
        self.effective_parameters = self.validate_effective_parameters()

    def validate_effective_parameters(self):
        cfg=self.model_cfg.SELECTIVE_REUSE
        if int(cfg.EVENT_FEATURE_CHANNELS)!=32 or int(cfg.BEV_CHANNELS)!=32 or self.event_lss.D!=59:
            raise ValueError('EVSRR requires 32-channel features and 59 depth bins')
        if self.event_lss.dbound != [1.0,60.0,1.0]:
            raise ValueError('EVSRR requires [1,60) depth samples with step 1')
        if not 0 <= self.semantic_painting.semantic_reliability_threshold <= 1:
            raise ValueError('semantic reliability threshold must be in [0,1]')
        backbone=self.event_backbone.img_backbone
        result=dict(model_version=self.model_version,admission=self.admission_mode,recovery=self.recovery_mode,
                    history_supervision=self.use_history_supervision,stereo=self.use_stereo,
                    depth_prediction_only=self.depth_prediction_only,depth_bins=self.event_lss.D,
                    geometry_sigma=self.geometry_prior.local_sigma,geometry_radius=self.geometry_prior.local_radius,
                    geometry_truncation=self.geometry_prior.truncate,
                    semantic_threshold=self.semantic_painting.semantic_reliability_threshold,
                    temporal_loss_reduction='sum',feature_channels=32,bev_layout=[32,264,132],
                    event_bins=backbone.patch_embed.proj.in_channels,embedding=backbone.patch_embed.proj.out_channels,
                    swin_depths=[len(stage.blocks) for stage in backbone.layers],
                    swin_heads=[stage.blocks[0].num_heads for stage in backbone.layers],
                    swin_windows=[stage.blocks[0].window_size for stage in backbone.layers],
                    FPN_channels=self.event_backbone.neck.out_channels,
                    xbound=list(self.event_lss.xbound),ybound=list(self.event_lss.ybound),zbound=list(self.event_lss.zbound),
                    image_scale=self.event_lss.default_image_scale,downsample=self.event_lss.downsample,
                    epsilon_det=self.correspondence.eps,tau_cov=self.geometry_prior.coverage_thresh,
                    lambda_geo=self.geometry_prior.lambda_geo,recovery_sigma=self.recovery_loss.depth_sigma,
                    recovery_radius=self.recovery_loss.depth_radius,auxiliary_loss_weights=self.loss_weights)
        if self.use_rscma:result['RSCMA']=dict(dimension=self.rs_cma.hidden_channels,scale=self.rs_cma.scale,
            local_window=self.rs_cma.local_window,heads=self.rs_cma.num_heads,tau_act=self.rs_cma.tau_act,
            alpha=self.rs_cma.alpha,delta=self.rs_cma.delta)
        return result

    def forward(self, batch_dict):
        self.require_batch_keys(batch_dict)
        num_steps = self.resolve_num_steps(batch_dict)
        if self.training:
            total_loss = None
            tb_dict = {}
            for time_index in range(num_steps):
                batch_dict = self.forward_one_step(batch_dict, time_index)
                det_loss, det_tb = self.dense_head.get_loss()
                batch_dict["selective_reuse"][time_index]["detection_loss"] = det_loss
                auxiliary = self.compute_auxiliary_loss(batch_dict, time_index) if (
                    self.use_history_supervision or self.use_stereo
                ) else {'loss_selective_reuse': det_loss.new_zeros(())}
                step_loss = det_loss + auxiliary["loss_selective_reuse"]
                total_loss = step_loss if total_loss is None else total_loss + step_loss
                tb_dict.update({f"{key}_t{time_index}": value for key, value in det_tb.items()})
                tb_dict.update({
                    f"{key}_t{time_index}": value.item() if torch.is_tensor(value) else value
                    for key, value in auxiliary.items()
                })
            tb_dict["loss_total"] = total_loss.item()
            return {"loss": total_loss}, tb_dict, {}

        predictions = []
        for time_index in range(num_steps):
            batch_dict = self.forward_one_step(batch_dict, time_index)
            pred_dicts = batch_dict["final_box_dicts"]
            recall_dict = {}
            for batch_index in range(batch_dict["batch_size"]):
                recall_dict = self.generate_recall_record(
                    pred_dicts[batch_index]["pred_boxes"], recall_dict, batch_index, batch_dict,
                    self.model_cfg.POST_PROCESSING.RECALL_THRESH_LIST, time_index,
                )
            predictions.append((pred_dicts, recall_dict))
        return predictions

    @staticmethod
    def remove_unused_fpn_heads(backbone):
        # All lateral scales still feed the selected fine FPN output. Its other
        # output-only convolutions never reach the loss; remove those weights
        # without changing the selected output or the backbone computation.
        used = set(range(len(backbone.model_cfg.IFN.ARGS["feat_extract_layer"])))
        for index in range(len(backbone.neck.fpn_convs)):
            if index not in used:
                backbone.neck.fpn_convs[index] = nn.Identity()

    def forward_one_step(self, batch_dict, time_index):
        current_feature = self.encode_event_sequence(batch_dict, batch_dict["events"], time_index)
        rec_left = self.naive_head(current_feature) if self.recovery_mode == "naive" else self.recovery_head(current_feature)
        need_prior = self.admission_mode != "event_only" or (self.training and self.use_history_supervision)
        corr = semantic_prior = geometry = None
        if need_prior:
            flow_fwd = batch_dict["flow_fwd"][:, time_index]
            # Correspondence still serves reliable supervision and R-SCMA when
            # final priors are transferred without reliability selection.
            corr = self.correspondence(flow_fwd, batch_dict["flow_bwd"][:, time_index],
                                       batch_dict['m_cons_pre_work' if self.model_version=='evsrr_revision_v2' else 'm_cons'][:, time_index])
            semantic_prior = self.semantic_painting(batch_dict["semantic_prior_t0"], flow_fwd, corr["m_cons"])
            semantic_gate = semantic_prior["m_sem"]
            if self.depth_prediction_only:
                if self.use_history_supervision:raise ValueError('prediction-only depth cannot supervise from historical geometry')
                depth_gate=torch.zeros_like(semantic_gate)
                depth_prior=rec_left['d_rec'];depth_support=None
            else:
                geometry = self.geometry_prior(batch_dict["depth_t0"], batch_dict["depth_valid_t0"],
                                               flow_fwd, corr["m_cons"], rec_left["depth_logits"])
                depth_gate = geometry["m_gate"]
                depth_prior=geometry['depth_prior'];depth_support=geometry['coverage'].unsqueeze(1)>0
            selection_options = {}
            if not self.semantic_gating:
                direct_semantic = self.semantic_painting(batch_dict["semantic_prior_t0"], flow_fwd,
                    corr["m_cons"], use_reliability=False)
                selection_options.update(semantic_selection_prior=direct_semantic["semantic_prior_tn"],
                    semantic_selection_mask=torch.ones_like(semantic_gate))
            if self.depth_prediction_only:
                selection_options['depth_selection_mask'] = torch.zeros_like(depth_gate)
                if self.semantic_gating:
                    selection_options['semantic_selection_mask'] = semantic_gate
            elif not self.geometry_gating:
                direct_geometry = self.geometry_prior(batch_dict["depth_t0"], batch_dict["depth_valid_t0"],
                    flow_fwd, corr["m_cons"], rec_left["depth_logits"], verify_geometry=False)
                selection_options.update(depth_selection_prior=direct_geometry['depth_prior'],
                    depth_selection_mask=torch.ones_like(depth_gate))
                if self.semantic_gating:
                    selection_options['semantic_selection_mask'] = semantic_gate
            elif not self.semantic_gating:
                selection_options['depth_selection_mask'] = depth_gate
            selection = self.selection(semantic_prior["semantic_prior_tn"], rec_left,
                                       depth_prior, depth_gate, semantic_gate,depth_support=depth_support,
                                       **selection_options)
        else:
            selection = {}
        if self.admission_mode == "event_only":
            selection.update(s_final=rec_left["s_rec"], d_final=rec_left["d_rec"])
        if self.depth_prediction_only:
            selection['d_final'] = rec_left['d_rec']
        semantic_feature = self.semantic_feature_proj(selection["s_final"])
        final_depth = selection["d_final"]
        current_context = rec_left["context"] if self.recovery_mode == "naive" else current_feature
        current_bev = self.event_lss(batch_dict, current_context + semantic_feature, final_depth)
        propagated_bev = image_bev = image_propagation = propagated_mask = None
        if self.use_rscma:
            propagated_event, propagated_mask = bilinear_forward_splat(
                batch_dict["history_event"], flow_fwd, corr["m_cons"], normalize=False
            )
            propagated_feature = self.encode_event_sequence(batch_dict, propagated_event.unsqueeze(1), 0)
            propagated_bev = self.event_lss(batch_dict, propagated_feature + semantic_feature, final_depth)
            image_propagation = self.image_propagation(
                batch_dict["images"]["camera_0"], flow_fwd, corr["m_cons"]
            )
            image_feature = self.encode_aligned_image(batch_dict, image_propagation["aligned_image"])
            image_bev = self.image_lss(batch_dict, self.image_feature_proj(image_feature) + semantic_feature, final_depth)
            fusion = self.rs_cma(current_bev, image_bev, propagated_bev)
        else:
            fusion = {"fused_bev": current_bev}
        rec_right = None
        if self.training and self.use_stereo:
            rec_right = self.recovery_head(self.encode_event_sequence(batch_dict, batch_dict["right_events"], time_index))
        batch_dict.setdefault("selective_reuse", {})[time_index] = {
            "corr": corr, "semantic_prior": semantic_prior, "geometry_prior": geometry,
            "selection": selection, "rec_left": rec_left, "rec_right": rec_right,
            "image_propagation": image_propagation, "propagated_event_mask": propagated_mask,
            "event_bev": current_bev, "propagated_event_bev": propagated_bev,
            "image_bev": image_bev, "fusion": fusion,
        }
        batch_dict["spatial_features_2d"] = fusion["fused_bev"]
        return self.dense_head(batch_dict, time_index)

    def compute_auxiliary_loss(self, batch_dict, time_index):
        state = batch_dict["selective_reuse"][time_index]
        rec_right = state["rec_right"]
        zero = state["rec_left"]["sem_logits"].sum() * 0 + state["rec_left"]["depth_logits"].sum() * 0
        recovery = {"loss_sem_rec": zero, "loss_dep_rec": zero}
        stereo = {"loss_sem_st": zero, "loss_dep_st": zero, "cross_view_valid_ratio": zero.detach()}
        selection = state["selection"]
        if self.use_history_supervision:
            # Independent/Joint differ in final selection, not supervision.
            recovery = self.recovery_loss(state["rec_left"], selection["s_prior"],
                                           state["geometry_prior"]["target_bin"], selection["m_instance"])
        if self.use_stereo:
            # Stereo also keeps joint admission and valid historical support.
            if rec_right is None:
                raise RuntimeError("right recovery is required for full stereo supervision")
            if self.model_version == 'evsrr_revision_v2':
                calibration = {k:batch_dict['stereo_'+k] for k in ('K_left','K_right','R','t')}
                stereo = self.stereo_loss(state['rec_left'],rec_right,state['geometry_prior']['depth_feat'],
                                          selection['m_instance'],calibration=calibration)
            else:
                baseline_fx = self.scale_baseline_fx(batch_dict["baseline_fx"])
                if torch.any(baseline_fx <= 0):raise ValueError("baseline_fx must be positive")
                stereo = self.stereo_loss(state["rec_left"],rec_right,state["geometry_prior"]["depth_feat"],
                                          selection["m_instance"],baseline_fx)
        total = (
            self.loss_weights["sem_rec"] * recovery["loss_sem_rec"]
            + self.loss_weights["dep_rec"] * recovery["loss_dep_rec"]
            + self.loss_weights["sem_st"] * stereo["loss_sem_st"]
            + self.loss_weights["dep_st"] * stereo["loss_dep_st"]
        )
        return {
            "loss_selective_reuse": total,
            "loss_sem_rec": recovery["loss_sem_rec"],
            "loss_dep_rec": recovery["loss_dep_rec"],
            "loss_sem_st": stereo["loss_sem_st"],
            "loss_dep_st": stereo["loss_dep_st"],
            "instance_ratio": selection["m_instance"].float().mean().detach() if self.use_history_supervision else zero.detach(),
            "stereo_valid_ratio": stereo["cross_view_valid_ratio"],
        }

    def require_batch_keys(self, batch_dict):
        required = {"events", "camera2ego_rots", "camera2ego_trans", "camera_intrinsics"}
        need_prior = self.admission_mode != "event_only" or (self.training and self.use_history_supervision)
        if need_prior:
            required |= {"flow_fwd", "semantic_prior_t0"}
            if not self.depth_prediction_only:required|={"depth_t0", "depth_valid_t0"}
            required |= {"flow_bwd", 'm_cons_pre_work' if self.model_version=='evsrr_revision_v2' else 'm_cons'}
        if self.use_rscma:
            required |= {"images", "history_event"}
        if self.training and self.use_stereo:
            required |= {"right_events"}
            required |= {'stereo_'+k for k in ('K_left','K_right','R','t')} if self.model_version == 'evsrr_revision_v2' else {'baseline_fx'}
        missing = sorted(required - set(batch_dict))
        if missing:
            raise KeyError(f"missing CenterPointSelectiveReuse inputs: {missing}")

    def encode_aligned_image(self, batch_dict, aligned_image):
        historical_images = batch_dict["images"]
        batch_dict["images"] = {"camera_0": aligned_image}
        batch_dict = self.image_backbone(batch_dict)
        layer = self.model_cfg.IMAGE_BACKBONE.IFN.ARGS["feat_extract_layer"][0] + "_feat2d"
        feature = batch_dict["image_features"][layer]["camera_0"]
        batch_dict["images"] = historical_images
        return feature

    def encode_event_sequence(self, batch_dict, sequence, time_index):
        original = batch_dict["events"]
        batch_dict["events"] = sequence
        batch_dict = self.event_backbone(batch_dict, time_index + 1)
        feature = batch_dict["event_features"]["layer1_feat2d"]
        batch_dict["events"] = original
        return feature

    def resolve_num_steps(self, batch_dict):
        if batch_dict["events"].dim() != 5:
            raise ValueError(f"events must be [B,TS,C,H,W], got {batch_dict['events'].shape}")
        steps = int(batch_dict["events"].shape[1])
        need_prior = self.admission_mode != "event_only" or (self.training and self.use_history_supervision)
        if need_prior:
            for key in ("flow_fwd", "flow_bwd", "m_cons",'m_cons_pre_work'):
                if key in batch_dict and batch_dict[key].shape[1] != steps:
                    raise ValueError(f"{key} time dimension must equal TIME_SLICES={steps}")
        if self.training and self.use_stereo and batch_dict["right_events"].shape[1] != steps:
            raise ValueError("right_events time dimension must match events")
        if isinstance(batch_dict.get("gt_boxes"), list) and len(batch_dict["gt_boxes"]) != steps:
            raise ValueError("gt_boxes time dimension must match events")
        return steps

    def scale_baseline_fx(self, baseline_fx):
        return baseline_fx * self.event_lss.default_image_scale / self.event_lss.downsample

    def update_global_step(self):
        self.global_step += 1

    @staticmethod
    def generate_recall_record(box_preds, recall_dict, batch_index, data_dict, thresh_list, time_index):
        if "gt_boxes" not in data_dict:
            return recall_dict
        gt_boxes = data_dict["gt_boxes"][time_index][batch_index]
        if not recall_dict:
            recall_dict = {"gt": 0}
            for threshold in thresh_list:
                recall_dict[f"roi_{threshold}"] = 0
                recall_dict[f"rcnn_{threshold}"] = 0
        last = gt_boxes.shape[0] - 1
        while last > 0 and gt_boxes[last].sum() == 0:
            last -= 1
        gt_boxes = gt_boxes[:last + 1]
        if gt_boxes.shape[0] == 0:
            return recall_dict
        iou = iou3d_nms_utils.boxes_iou3d_gpu(box_preds[:, :7], gt_boxes[:, :7]) if box_preds.shape[0] else None
        for threshold in thresh_list:
            if iou is not None and iou.shape[0]:
                recall_dict[f"rcnn_{threshold}"] += (iou.max(dim=0)[0] > threshold).sum().item()
        recall_dict["gt"] += gt_boxes.shape[0]
        return recall_dict
