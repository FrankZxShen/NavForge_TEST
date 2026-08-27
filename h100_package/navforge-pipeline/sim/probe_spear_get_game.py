#!/usr/bin/env python3
"""Probe the macOS SPEAR Editor path without running the full UE bridge.

This intentionally stops after ``get_game()`` and two read-only navmesh samples.
It is the narrow diagnostic for the historical Editor-idle stall where navigation
reported 12 remaining build tasks indefinitely.
"""

import argparse
import os
import time

import numpy as np
import spear


HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_CONFIG = os.path.realpath(os.path.join(HERE, "user_config_editor_mac.yaml"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--num-points", type=int, default=128)
    args = parser.parse_args()

    config_path = os.path.realpath(args.config)
    print("config=%s" % config_path, flush=True)
    config = spear.get_config(user_config_files=[config_path])
    spear.configure_system(config=config)

    instance = spear.Instance(config=config)
    try:
        start_time = time.time()
        game = instance.get_game()
        print("get_game_returned_seconds=%.3f" % (time.time() - start_time), flush=True)

        with instance.begin_frame():
            engine_idle = game.async_loading_service.is_engine_idle(verbose=True)
            navigation_idle, remaining_build_tasks = \
                game.async_loading_service.is_navigation_system_idle(verbose=True)
            sp_navigation_system = game.get_unreal_object(uclass="USpNavigationSystemV1")
            navigation_system = sp_navigation_system.GetNavigationSystem()
            navigation_data = sp_navigation_system.GetNavDataForAgentName(
                NavigationSystem=navigation_system, AgentName="Default")
            points_1 = game.navigation_service.get_random_points(
                navigation_data=navigation_data, num_points=args.num_points)
        with instance.end_frame():
            pass

        instance.step(num_frames=3)
        with instance.begin_frame():
            points_2 = game.navigation_service.get_random_points(
                navigation_data=navigation_data, num_points=args.num_points)
        with instance.end_frame():
            pass

        points_1 = np.asarray(points_1)
        points_2 = np.asarray(points_2)
        print("engine_idle=%s" % engine_idle, flush=True)
        print("navigation_idle=%s" % navigation_idle, flush=True)
        print("num_remaining_build_tasks=%s" % remaining_build_tasks, flush=True)
        print("nav_points_first=%d shape=%s" % (len(points_1), points_1.shape), flush=True)
        print("nav_points_second=%d shape=%s" % (len(points_2), points_2.shape), flush=True)
        print("nav_point_count_difference=%d" % abs(len(points_2) - len(points_1)), flush=True)
        if not engine_idle or not navigation_idle or remaining_build_tasks != 0:
            return 2
        if points_1.ndim != 2 or points_1.shape[1] != 3 or len(points_1) == 0:
            return 3
        if points_2.ndim != 2 or points_2.shape[1] != 3 or len(points_2) == 0:
            return 4
        return 0
    finally:
        instance.close()


if __name__ == "__main__":
    raise SystemExit(main())
