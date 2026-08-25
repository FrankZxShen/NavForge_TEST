#!/usr/bin/env python3
"""
并行评测启动器：1 个检测服务 + N 个 Worker。

用法:
  cd /workdir/szx/NavForge_TEST/SAGE
  unset __EGL_VENDOR_LIBRARY_DIRS && export HF_HUB_OFFLINE=1
  python scripts/eval_launcher.py \
    -cf /workdir/szx/navforge_work/Rounds/navforge_r1b_run/eval_cfgs/eval_pi0_heldout.yaml \
    --n-workers 20 \
    --detection-gpu 1 \
    --devices 2,3 \
    --scene-list 4ok3usBNeis,6s7QHgap2fW,...

Worker 数量按 CPU/RAM 上限设置（不按 GPU 数）。
检测服务独占一张卡（--detection-gpu），Worker 用剩余卡做 Habitat 渲染。
"""
import os, sys, argparse, logging, json, time, math, random
import multiprocessing as mp
import numpy as np

_SAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAGE_DIR not in sys.path:
    sys.path.insert(0, _SAGE_DIR)

from scripts.detection_service import detection_service_main


def worker_process(
    worker_id, cfg_path, scene_name, episode_idx, split,
    request_queue, response_queue, result_dir, render_gpu,
):
    """Worker 进程：运行一个 episode。"""
    import torch
    from omegaconf import OmegaConf
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.environ["CUDA_VISIBLE_DEVICES"] = str(render_gpu)
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HABITAT_SIM_LOG"] = "quiet"
    os.environ["MAGNUM_LOG"] = "quiet"

    from src.habitat import pose_habitat_to_tsdf
    from src.geom import get_cam_intr, get_scene_bnds
    from src.tsdf_planner import TSDFPlanner, Frontier, SnapShot
    from src.scene_goatbench_remote import SceneGoatbenchRemote
    from src.utils import resize_image, calc_agent_subtask_distance, get_pts_angle_goatbench
    from src.goatbench_utils import prepare_goatbench_navigation_goals
    from src.query_vlm_goatbench import query_vlm_for_response

    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    cfg.output_dir = result_dir

    logging.info(f"[Worker {worker_id}] Starting {scene_name} ep{episode_idx}")

    # 加载场景数据
    all_scene_ids = os.listdir(cfg.scene_data_path + "/train") + os.listdir(cfg.scene_data_path + "/val")
    scene_id = [sid for sid in all_scene_ids if scene_name in sid][0]

    scene_data = json.load(open(os.path.join(cfg.test_data_dir, f"{scene_name}.json")))
    if split <= 0:
        episodes = scene_data["episodes"]
    else:
        episodes = scene_data["episodes"][split - 1:split]

    episode = episodes[episode_idx]
    all_goals = scene_data["goals"]

    goal_types, goals = prepare_goatbench_navigation_goals(
        scene_name=scene_name, episode=episode, all_navigation_goals=all_goals
    )

    pts, angle = get_pts_angle_goatbench(episode["start_position"], episode["start_rotation"])

    # 加载场景（不加载 YOLO+SAM，使用远程检测）
    cfg_cg = OmegaConf.load(cfg.concept_graph_config_path)
    OmegaConf.resolve(cfg_cg)

    scene = SceneGoatbenchRemote(
        scene_id, cfg, cfg_cg,
        detection_queue=request_queue,
        response_queue=response_queue,
    )

    floor_height = pts[1]
    tsdf_bnds, scene_size = get_scene_bnds(scene.pathfinder, floor_height)
    num_step = int(math.sqrt(scene_size) * cfg.max_step_room_size_ratio)
    num_step = max(num_step, 50)

    tsdf_planner = TSDFPlanner(
        vol_bnds=tsdf_bnds, voxel_size=cfg.tsdf_grid_size,
        floor_height=floor_height, floor_height_offset=0,
        pts_init=pts, init_clearance=cfg.init_clearance * 2,
        save_visualization=False,
    )

    # 运行 subtasks
    global_step = -1
    for subtask_idx, (goal_type, subtask_goal) in enumerate(zip(goal_types, goals)):
        subtask_metadata = dict(subtask_goal) if isinstance(subtask_goal, dict) else {
            "question": getattr(subtask_goal, "question", ""),
            "task_type": getattr(subtask_goal, "task_type", ""),
            "class": getattr(subtask_goal, "class", ""),
            "image": getattr(subtask_goal, "image", ""),
            "goal_obj_ids": getattr(subtask_goal, "goal_obj_ids", []),
            "viewpoints": getattr(subtask_goal, "viewpoints", []),
            "gt_subtask_explore_dist": getattr(subtask_goal, "gt_subtask_explore_dist", 0),
        }

        goal_obj_ids_mapping = {oid: [] for oid in subtask_metadata.get("goal_obj_ids", [])}
        tsdf_planner.max_point = None
        tsdf_planner.target_point = None
        max_point_choice = None
        cnt_step = -1

        while cnt_step < num_step - 1:
            cnt_step += 1
            global_step += 1

            # 观察角度
            if cnt_step == 0:
                angle_increment = cfg.extra_view_angle_deg_phase_2 * np.pi / 180
                total_views = 1 + cfg.extra_view_phase_2
            else:
                angle_increment = cfg.extra_view_angle_deg_phase_1 * np.pi / 180
                total_views = 1 + cfg.extra_view_phase_1
            all_angles = [angle + angle_increment * (i - total_views // 2) for i in range(total_views)]
            main_angle = all_angles.pop(total_views // 2)
            all_angles.append(main_angle)

            rgb_egocentric_views = []
            all_added_obj_ids = []

            for view_idx, ang in enumerate(all_angles):
                obs, cam_pose = scene.get_observation(pts, angle=ang)
                rgb = obs["color_sensor"]
                depth = obs["depth_sensor"]
                semantic_obs = obs["semantic_sensor"]

                obs_file_name = f"{global_step}-view_{view_idx}.png"

                with torch.no_grad():
                    annotated_rgb, added_obj_ids, target_obj_id_mapping = scene.update_scene_graph_remote(
                        image_rgb=rgb[..., :3], depth=depth, intrinsics=cfg.cam_intr if hasattr(cfg, 'cam_intr') else get_cam_intr(cfg.hfov, cfg.img_height, cfg.img_width),
                        cam_pos=cam_pose, pts=pts, pts_voxel=tsdf_planner.habitat2voxel(pts),
                        img_path=obs_file_name, frame_idx=cnt_step * total_views + view_idx,
                        semantic_obs=semantic_obs, gt_target_obj_ids=subtask_metadata.get("goal_obj_ids", []),
                    )

                    scene.all_observations[obs_file_name] = rgb
                    rgb_egocentric_views.append(resize_image(rgb, cfg.prompt_h, cfg.prompt_w))

                    for gt_id, det_id in target_obj_id_mapping.items():
                        if gt_id in goal_obj_ids_mapping:
                            goal_obj_ids_mapping[gt_id].append(det_id)
                    all_added_obj_ids += added_obj_ids

                scene.periodic_cleanup_objects(frame_idx=cnt_step * total_views + view_idx, pts=pts)

                tsdf_planner.integrate(
                    color_im=rgb, depth_im=depth,
                    cam_intr=get_cam_intr(cfg.hfov, cfg.img_height, cfg.img_width),
                    cam_pose=pose_habitat_to_tsdf(cam_pose), obs_weight=1.0,
                    margin_h=int(cfg.margin_h_ratio * cfg.img_height),
                    margin_w=int(cfg.margin_w_ratio * cfg.img_width),
                    explored_depth=cfg.explored_depth,
                )

            # 更新 Snapshots
            all_added_obj_ids = [oid for oid in all_added_obj_ids if oid in scene.objects]
            for obj_id, obj in scene.objects.items():
                if np.linalg.norm(obj["bbox"].center[[0, 2]] - pts[[0, 2]]) < cfg.scene_graph.obj_include_dist + 0.5:
                    all_added_obj_ids.append(obj_id)
            scene.update_snapshots(obj_ids=set(all_added_obj_ids), min_detection=cfg.min_detection)

            # Frontier
            tsdf_planner.update_frontier_map(
                pts=pts, cfg=cfg.planner, scene=scene, cnt_step=cnt_step,
                save_frontier_image=False, eps_frontier_dir="",
                prompt_img_size=(cfg.prompt_h, cfg.prompt_w),
            )

            # VLM 查询
            if cfg.choose_every_step:
                if tsdf_planner.max_point is not None and type(tsdf_planner.max_point) == Frontier:
                    tsdf_planner.max_point = None
                    tsdf_planner.target_point = None

            if tsdf_planner.max_point is None and tsdf_planner.target_point is None:
                vlm_response = query_vlm_for_response(
                    subtask_metadata=subtask_metadata, scene=scene,
                    tsdf_planner=tsdf_planner, rgb_egocentric_views=rgb_egocentric_views,
                    cfg=cfg, verbose=False,
                )
                if vlm_response is None:
                    break
                max_point_choice, n_filtered = vlm_response
                tsdf_planner.set_next_navigation_point(
                    choice=max_point_choice, pts=pts, objects=scene.objects,
                    cfg=cfg.planner, pathfinder=scene.pathfinder,
                )

            # Agent 步进
            return_values = tsdf_planner.agent_step(
                pts=pts, angle=angle, objects=scene.objects, snapshots=scene.snapshots,
                pathfinder=scene.pathfinder, cfg=cfg.planner,
                path_points=None, save_visualization=False,
            )
            if return_values[0] is None:
                break
            pts, angle, pts_voxel, fig, _, target_arrived = return_values

            if type(max_point_choice) == SnapShot and target_arrived:
                break

    logging.info(f"[Worker {worker_id}] Finished {scene_name} ep{episode_idx}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-cf", "--cfg", required=True)
    parser.add_argument("--n-workers", type=int, default=20)
    parser.add_argument("--detection-gpu", type=int, default=1)
    parser.add_argument("--render-gpus", default="2,3", help="Comma-separated GPU IDs for rendering")
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--scene-list", required=True, help="Comma-separated scene names")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.cfg)
    OmegaConf.resolve(cfg)

    render_gpus = [int(g) for g in args.render_gpus.split(",")]
    scenes = args.scene_list.split(",")

    # 创建队列
    request_queue = mp.Queue()
    response_queues = {i: mp.Queue() for i in range(args.n_workers)}

    # 启动检测服务
    det_proc = mp.Process(
        target=detection_service_main,
        args=(request_queue, response_queues, cfg.yolo_model_name, cfg.sam_model_name,
              cfg.class_set, "data/scannet200_classes.txt", args.detection_gpu),
        daemon=True,
    )
    det_proc.start()
    logging.info(f"Detection service started on GPU {args.detection_gpu}")

    # 分配任务：每个 scene 10 个 episode
    tasks = []
    for scene in scenes:
        for ep in range(10):
            tasks.append((scene, ep))

    # 启动 workers
    workers = []
    for i, (scene, ep) in enumerate(tasks[:args.n_workers]):
        gpu = render_gpus[i % len(render_gpus)]
        proc = mp.Process(
            target=worker_process,
            args=(i, args.cfg, scene, ep, args.split,
                  request_queue, response_queues[i], cfg.output_dir, gpu),
        )
        proc.start()
        workers.append(proc)
        logging.info(f"Worker {i} started: {scene} ep{ep} on GPU {gpu}")

    # 等待所有 workers 完成
    for w in workers:
        w.join()

    # 关闭检测服务
    request_queue.put(None)
    det_proc.join(timeout=10)

    logging.info("All workers finished.")


if __name__ == "__main__":
    main()
