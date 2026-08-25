#!/usr/bin/env python3
"""
检测服务：常驻 GPU，处理 YOLO+SAM+CLIP 推理。
Worker 通过 multiprocessing.Queue 发送请求。

用法（由 eval_launcher.py 启动，不直接运行）:
  见 eval_launcher.py
"""
import os, sys, time, logging
import multiprocessing as mp
import numpy as np
import torch

_SAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAGE_DIR not in sys.path:
    sys.path.insert(0, _SAGE_DIR)


def detection_service_main(
    request_queue,
    response_queues,
    yolo_model_name,
    sam_model_name,
    class_set,
    scannet_classes_path,
    device_id,
):
    """Detection service 进程主函数。"""
    from ultralytics import SAM, YOLOWorld
    import open_clip
    import supervision as sv
    from src.conceptgraph.utils.general_utils import ObjectClasses, filter_detections
    from src.conceptgraph.utils.model_utils import compute_clip_features_batched

    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    logging.info(f"[DetService] Starting on GPU {device_id}")

    # 加载模型
    det_model = YOLOWorld(yolo_model_name)
    sam_pred = SAM(sam_model_name)
    clip_m, _, clip_p = open_clip.create_model_and_transforms("ViT-B-32", "laion2b_s34b_b79k")
    clip_t = open_clip.get_tokenizer("ViT-B-32")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    clip_m = clip_m.to(dev)

    obj_cls = ObjectClasses(
        classes_file_path=scannet_classes_path,
        bg_classes=[], skip_bg=False, class_set=class_set,
    )
    det_model.set_classes(obj_cls.get_classes_arr())
    logging.info("[DetService] Ready. Waiting for requests...")

    total_requests = 0
    total_time = 0.0

    while True:
        try:
            req = request_queue.get(timeout=1.0)
        except Exception:
            continue

        if req is None:  # Poison pill
            break

        req_id, worker_id, img_bytes, shape, conf = req
        t0 = time.perf_counter()

        # 反序列化图像
        img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(shape)

        # YOLO 检测
        results = det_model.predict(img, conf=conf, verbose=False)
        confs = results[0].boxes.conf.cpu().numpy()
        cids = results[0].boxes.cls.cpu().numpy().astype(int)
        xyxy_tensor = results[0].boxes.xyxy
        xyxy_np = xyxy_tensor.cpu().numpy()

        # SAM 分割
        if xyxy_tensor.numel() != 0:
            sam_out = sam_pred.predict(img, bboxes=xyxy_tensor, verbose=False)
            masks_np = sam_out[0].masks.data.cpu().numpy()
        else:
            masks_np = np.empty((0, *img.shape[:2]), dtype=np.float64)

        # 创建 Detections
        det = sv.Detections(xyxy=xyxy_np, confidence=confs, class_id=cids, mask=masks_np)

        labels = [f"{obj_cls.get_classes_arr()[cid]} {i}" for i, cid in enumerate(cids)]

        # 过滤
        det_f, labels_f = filter_detections(
            image=img, detections=det, classes=obj_cls, given_labels=labels,
            iou_threshold=0.5, min_mask_size_ratio=0.001, confidence_threshold=0.15,
        )

        if det_f is None or len(det_f) == 0:
            resp = (req_id,
                    np.empty((0, 4), dtype=np.float32),
                    np.empty(0, dtype=np.float32),
                    np.empty(0, dtype=np.int32),
                    np.empty((0, *img.shape[:2]), dtype=np.float64),
                    [], np.empty((0, 512), dtype=np.float32),
                    np.empty((0, 512), dtype=np.float32), [])
        else:
            # CLIP 特征
            crops, feats, tfeats = compute_clip_features_batched(
                img, det_f, clip_m, clip_p, clip_t, obj_cls.get_classes_arr(), dev,
            )
            resp = (req_id, det_f.xyxy, det_f.confidence, det_f.class_id,
                    det_f.mask, crops, feats, tfeats, labels_f)

        dt = time.perf_counter() - t0
        total_requests += 1
        total_time += dt
        logging.info(f"[DetService] req {req_id}: {len(det_f) if det_f else 0} objs, "
                     f"{dt:.2f}s (avg {total_time/total_requests:.2f}s)")

        # 发送响应
        if worker_id in response_queues:
            response_queues[worker_id].put(resp)

    logging.info(f"[DetService] Shutdown. {total_requests} requests, avg {total_time/max(total_requests,1):.2f}s")
