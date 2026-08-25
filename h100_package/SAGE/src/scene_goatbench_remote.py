"""
SceneGoatbenchRemote: 使用远程检测服务的 Scene 包装类。
替代 scene_goatbench.py 中的 Scene，用于多 Worker 并行。

检测服务处理 YOLO+SAM+CLIP，Worker 只做：
- Habitat 渲染
- TSDF 更新
- VLM 查询
- Agent 步进
"""
import os, sys, time, logging
import numpy as np
import multiprocessing as mp

_SAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAGE_DIR not in sys.path:
    sys.path.insert(0, _SAGE_DIR)

from src.scene_goatbench import Scene


class SceneGoatbenchRemote(Scene):
    """
    继承 Scene，但将 YOLO+SAM+CLIP 推理委托给远程检测服务。
    """

    def __init__(self, scene_id, cfg, graph_cfg, detection_queue, response_queue,
                 clip_model=None, clip_preprocess=None, clip_tokenizer=None):
        # 不加载 YOLO+SAM 模型（传 None）
        super().__init__(
            scene_id, cfg, graph_cfg,
            detection_model=None,  # 不加载
            sam_predictor=None,    # 不加载
            clip_model=clip_model,
            clip_preprocess=clip_preprocess,
            clip_tokenizer=clip_tokenizer,
        )
        self.detection_queue = detection_queue
        self.response_queue = response_queue
        self._req_counter = 0

    def _remote_detect(self, image_rgb, conf=0.1):
        """发送图像到检测服务，等待结果。"""
        self._req_counter += 1
        req_id = self._req_counter

        # 序列化图像
        img_bytes = image_rgb.tobytes()
        shape = image_rgb.shape

        # 发送请求
        self.detection_queue.put((req_id, id(self.response_queue), img_bytes, shape, conf))

        # 等待响应
        while True:
            try:
                resp = self.response_queue.get(timeout=30.0)
                if resp[0] == req_id:
                    return resp[1:]  # 去掉 req_id
            except Exception:
                logging.warning(f"Detection timeout for req {req_id}")
                continue

    def update_scene_graph_remote(self, image_rgb, depth, intrinsics, cam_pos,
                                   pts, pts_voxel, img_path, frame_idx,
                                   semantic_obs=None, gt_target_obj_ids=None):
        """使用远程检测服务的 update_scene_graph。"""
        import supervision as sv
        from src.conceptgraph.utils.general_utils import filter_detections
        from src.conceptgraph.utils.model_utils import compute_clip_features_batched
        from src.conceptgraph.slam.slam_classes import DetectionDict, to_tensor
        from src.conceptgraph.slam.utils import (
            detections_to_obj_pcd_and_bbox, init_process_pcd, get_bounding_box,
            resize_gobs, filter_gobs, merge_obj2_into_obj1,
            processing_needed, denoise_objects, filter_objects, merge_objects,
        )
        from src.conceptgraph.slam.mapping import (
            compute_spatial_similarities, compute_visual_similarities,
            aggregate_similarities, match_detections_to_objects,
        )
        from src.conceptgraph.utils.ious import mask_subtract_contained
        from src.tsdf_planner import SnapShot
        from collections import Counter
        import torch
        import random

        # 远程检测
        t0 = time.perf_counter()
        result = self._remote_detect(image_rgb)
        dt = time.perf_counter() - t0
        logging.debug(f"Remote detection: {dt:.2f}s")

        xyxy_np, confidences, detection_class_ids, masks_np, image_crops, image_feats, text_feats, detection_class_labels = result

        if len(xyxy_np) == 0:
            return image_rgb, [], {}

        # Create detections
        curr_det = sv.Detections(
            xyxy=xyxy_np,
            confidence=confidences,
            class_id=detection_class_ids,
            mask=masks_np,
        )

        # Filter detections
        curr_det, labels = filter_detections(
            image=image_rgb, detections=curr_det, classes=self.obj_classes,
            given_labels=detection_class_labels,
            iou_threshold=self.cfg_cg.object_detection_iou_threshold,
            min_mask_size_ratio=self.cfg_cg.min_mask_size_ratio,
            confidence_threshold=self.cfg_cg.object_detection_confidence_threshold,
        )
        if curr_det is None:
            return image_rgb, [], {}

        # 使用远程返回的 CLIP features
        raw_gobs = {
            "xyxy": curr_det.xyxy,
            "confidence": curr_det.confidence,
            "class_id": curr_det.class_id,
            "mask": curr_det.mask,
            "classes": self.obj_classes.get_classes_arr(),
            "image_crops": image_crops,
            "image_feats": image_feats,
            "text_feats": text_feats,
            "detection_class_labels": detection_class_labels,
        }

        # 后续处理（与原 update_scene_graph 相同）
        resized_gobs = resize_gobs(raw_gobs, image_rgb)
        filtered_gobs = filter_gobs(
            resized_gobs, image_rgb, skip_bg=self.cfg_cg.skip_bg,
            BG_CLASSES=self.obj_classes.get_bg_classes_arr(),
            mask_area_threshold=self.cfg_cg.mask_area_threshold,
            max_bbox_area_ratio=self.cfg_cg.max_bbox_area_ratio,
            mask_conf_threshold=self.cfg_cg.mask_conf_threshold,
        )
        gobs = filtered_gobs

        if len(gobs["mask"]) == 0:
            return image_rgb, [], {}

        gobs["mask"] = mask_subtract_contained(gobs["xyxy"], gobs["mask"])

        # 3D 点云和 BBox（CPU-bound）
        obj_pcds_and_bboxes = detections_to_obj_pcd_and_bbox(
            depth_array=depth, masks=gobs["mask"],
            cam_K=intrinsics[:3, :3], image_rgb=image_rgb,
            trans_pose=cam_pos, min_points_threshold=self.cfg_cg.min_points_threshold,
            spatial_sim_type=self.cfg_cg.spatial_sim_type,
            obj_pcd_max_points=self.cfg_cg.obj_pcd_max_points, device=self.device,
        )

        for obj in obj_pcds_and_bboxes:
            if obj:
                obj["pcd"] = init_process_pcd(
                    pcd=obj["pcd"], downsample_voxel_size=self.cfg_cg.downsample_voxel_size,
                    dbscan_remove_noise=self.cfg_cg.dbscan_remove_noise,
                    dbscan_eps=self.cfg_cg.dbscan_eps, dbscan_min_points=self.cfg_cg.dbscan_min_points,
                )
                obj["bbox"] = get_bounding_box(spatial_sim_type=self.cfg_cg.spatial_sim_type, pcd=obj["pcd"])

        if all([obj is None for obj in obj_pcds_and_bboxes]):
            return image_rgb, [], {}

        gobs["bbox"] = [obj["bbox"] if obj is not None else None for obj in obj_pcds_and_bboxes]
        gobs["pcd"] = [obj["pcd"] if obj is not None else None for obj in obj_pcds_and_bboxes]

        # 距离过滤
        gobs = self.filter_gobs_with_distance(pts, gobs)

        # 创建 detection list
        detection_list = self.make_detection_list_from_pcd_and_gobs(gobs, img_path, self.obj_classes)

        if len(detection_list) == 0:
            return image_rgb, [], {}

        # 目标对象匹配
        target_obj_id_mapping = {}
        if semantic_obs is not None:
            from src.geom import IoU
            for target_gt_id in gt_target_obj_ids:
                target_obj_mask = semantic_obs == target_gt_id
                if np.sum(target_obj_mask) / (target_obj_mask.shape[0] * target_obj_mask.shape[1]) > 0.0001:
                    max_iou = -1
                    max_iou_obj_id = None
                    for idx, obj_id in enumerate(detection_list.keys()):
                        detected_mask = gobs["mask"][idx]
                        iou_score = IoU(detected_mask, target_obj_mask)
                        if iou_score > max_iou:
                            max_iou = iou_score
                            max_iou_obj_id = obj_id
                    if max_iou > self.cfg.scene_graph.target_obj_iou_threshold:
                        target_obj_id_mapping[target_gt_id] = max_iou_obj_id

        # 创建 Snapshot
        frame = SnapShot(image=img_path, color=(random.random(), random.random(), random.random()), obs_point=pts_voxel)
        frame.full_obj_list = {obj_id: detection_list[obj_id]["conf"] for obj_id in detection_list.keys()}

        det_visual_prompt = sv.Detections(xyxy=gobs["xyxy"], class_id=gobs["class_id"])

        if len(self.objects) == 0:
            self.objects.update(detection_list)
            det_visual_prompt.data["obj_id"] = list(detection_list.keys())
            frame.visual_prompt = det_visual_prompt
            self.frames[img_path] = frame
            annotated_image = image_rgb
            added_obj_ids = list(detection_list.keys())
        else:
            # 匹配和合并
            spatial_sim = compute_spatial_similarities(
                spatial_sim_type=self.cfg_cg.spatial_sim_type,
                detection_list=detection_list, objects=self.objects,
                downsample_voxel_size=self.cfg_cg.downsample_voxel_size,
            )
            visual_sim = compute_visual_similarities(detection_list, self.objects)
            agg_sim = aggregate_similarities(
                match_method=self.cfg_cg.match_method, phys_bias=self.cfg_cg.phys_bias,
                spatial_sim=spatial_sim, visual_sim=visual_sim,
            )
            match_indices = match_detections_to_objects(
                agg_sim=agg_sim, detection_threshold=self.cfg_cg.sim_threshold,
                existing_obj_ids=list(self.objects.keys()),
                detected_obj_ids=list(detection_list.keys()),
            )
            visualize_captions, target_obj_id_mapping, added_obj_ids, all_obj_ids = self.merge_obj_matches(
                detection_list=detection_list, match_indices=match_indices,
                obj_classes=self.obj_classes, snapshot=frame,
                target_obj_id_mapping=target_obj_id_mapping,
            )
            det_visual_prompt.data["obj_id"] = all_obj_ids
            frame.visual_prompt = det_visual_prompt
            self.frames[img_path] = frame
            annotated_image = image_rgb

        return annotated_image, added_obj_ids, target_obj_id_mapping
