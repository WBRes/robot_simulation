import math
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
from navigation_algorithms import GlobalPathPlanner
from simulation import (
    Robot, Person, Cyclist, Litter, Car, PublicPlace, Tree, Building,
    build_lidar_obstacles, log_event, reset_log, LIDAR_RADII, TICK_RATE,
)


class RobotEnvWaypoints(gym.Env):
    SPEED_MULTIPLIER = 2
    metadata = {'render_modes': ['human'], 'render_fps': TICK_RATE * SPEED_MULTIPLIER}

    WIDTH, HEIGHT = 800, 600
    BIKE_PATH_Y = 150
    PIXELS_PER_METER = 20
    METERS_PER_PIXEL = 1.0 / PIXELS_PER_METER

    WAYPOINTS = [(100, 100), (700, 100), (700, 500),
                 (100, 500), (400, 300), (100, 500)]

    MAX_LINEAR_SPEED = 0.5
    MAX_ANGULAR_SPEED = 2.0

    COLLECT_RADIUS = 30
    COLLISION_RADIUS = 12
    ROBOT_RADIUS = 13.0
    FENCE_MARGIN = 12.0
    LITTER_OBJ_MARGIN = 6.0

    DEFAULT_MAX_STEPS = 20000
    DEFAULT_WP_RADIUS = 40

    # Награды
    R_STEP = -0.2
    R_PROGRESS = 0.2
    R_WAYPOINT = 80.0
    R_ROUTE_DONE = 100.0
    R_LITTER = 150.0
    R_ALL_LITTER = 500.0
    R_COLLISION_STATIC = -30.0
    R_COLLISION_DYNAMIC = -50.0
    R_BOUNDARY = -10.0

    def __init__(self, render_mode=None, max_steps=None, num_waypoints=None,
                 stage=1, fsm_enabled=True, reward_kwargs=None, env_kwargs=None):
        super().__init__()
        self.render_mode = render_mode
        self._prev_fsm_state = None

        # Базовая конфигурация
        cfg = {
            'wp': 6,
            'wp_radius': self.DEFAULT_WP_RADIUS,
            'max_steps': self.DEFAULT_MAX_STEPS,
            'num_cars': 1,
            'num_places': 1,
            'num_trees': 1,
            'num_people': 0,
            'num_cyclists': 0,
            'num_buildings': 0,
            'litters_range': (1, 2),
            'fsm_enabled': fsm_enabled,
        }

        # Автоматическая настройка по stage
        if stage == 2:
            cfg.update({
                'num_cars': 3,
                'num_places': 3,
                'num_trees': 5,
                'num_people': 3,
                'num_cyclists': 1,
                'num_buildings': 3,
                'litters_range': (4, 6),
            })


        if env_kwargs:
            cfg.update(env_kwargs)

        self.cfg = cfg
        self.fsm_enabled = fsm_enabled
        n_wp = num_waypoints if num_waypoints is not None else cfg.get('wp', 6)
        self.route = list(self.WAYPOINTS[:n_wp])
        self.max_steps = max_steps if max_steps is not None else cfg.get('max_steps', self.DEFAULT_MAX_STEPS)
        self.waypoint_radius = cfg.get('wp_radius', self.DEFAULT_WP_RADIUS)

        self.stage = stage
        self.NUM_PEOPLE = cfg.get('num_people', 0)
        self.NUM_CYCLISTS = cfg.get('num_cyclists', 0)
        self.NUM_LITTERS = 2
        self.NUM_CARS = cfg.get('num_cars', 1)
        self.NUM_PLACES = cfg.get('num_places', 1)
        self.NUM_TREES = cfg.get('num_trees', 1)
        self.NUM_BUILDINGS = cfg.get('num_buildings', 0)
        self.litters_range = cfg.get('litters_range', (1, 2))

        self.OBS_SIZE = 85

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                            shape=(self.OBS_SIZE,), dtype=np.float32)

        self.robot = None
        self.people, self.cyclists, self.litters = [], [], []
        self.cars, self.places, self.trees = [], [], []
        self.wp_idx = 0
        self.phase = 'route'
        self.step_count = 0
        self.prev_target_dist = None
        self.prev_litter_dist = None
        self.initial_litters = 1

        self.screen = None
        self.clock = None
        self.font = None

        self.stats = {
            'litter_collected': 0,
            'collisions_static': 0,
            'collisions_dynamic': 0,
            'distance_traveled': 0.0,
            'episodes_completed': 0,
            'total_reward': 0.0,
            'waypoints_completed': 0,
            'circles_completed': 0,
        }

        self.buildings = []

        self.collision_cd = 0
        self.boundary_cd = 0

        self._stuck_x = self.WIDTH // 2
        self._stuck_y = self.HEIGHT // 2
        self._stuck_steps = 0

        self.emergency_ticks = 0
        self._last_recovery_count = 0

        self.log_enabled = True
        self.show_all_objects = False
        self._place_visits = {}
        self._detected_litters = set()
        reset_log()
        log_event("Запуск симуляции")

        if self.fsm_enabled:
            from hybrid_fsm import HybridFSMController
            self.fsm = HybridFSMController(self)
        else:
            self.fsm = None

        if reward_kwargs is not None:
            for key, value in reward_kwargs.items():
                if hasattr(self, key):
                    setattr(self, key, float(value))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        random.seed(int(self.np_random.integers(0, 2**31 - 1)))
        cfg = self.cfg

        if 'litters_range' in cfg:
            self.NUM_LITTERS = int(self.np_random.integers(
                cfg['litters_range'][0], cfg['litters_range'][1] + 1))
        else:
            self.NUM_LITTERS = cfg.get('litters', 2)

        if hasattr(self, 'logger'):
            self.logger.start_episode()

        self.step_count = 0
        self.wp_idx = 0
        self.phase = 'route'
        self.prev_target_dist = None
        self.prev_litter_dist = None
        self.collision_cd = 0
        self.boundary_cd = 0

        self.emergency_ticks = 0
        self._last_recovery_count = 0

        for key in self.stats:
            if key != 'episodes_completed':
                self.stats[key] = 0.0 if key == 'distance_traveled' else 0

        # Здания
        self.buildings = []
        building_configs = [
            ((100, 300), (200, 350), (80, 120), (80, 120)),
            ((500, 650), (200, 350), (80, 120), (80, 120)),
            ((250, 500), (360, 420), (80, 120), (40, 60)),
        ]

        for i, (xr, yr, wr, hr) in enumerate(building_configs):
            if i >= self.NUM_BUILDINGS:
                break
            for attempt in range(50):
                x = float(self.np_random.uniform(xr[0], xr[1]))
                y = float(self.np_random.uniform(yr[0], yr[1]))
                w = float(self.np_random.uniform(wr[0], wr[1]))
                h = float(self.np_random.uniform(hr[0], hr[1]))
                if y + h > 480 or y < 180:
                    continue
                if x + w > 680 and y + h > 380:
                    continue
                if x < 40 or x + w > 760 or y < 40 or y + h > 560:
                    continue
                polygon = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
                building = Building(polygon)
                valid = True
                gap = 60.0
                for ob in self.buildings:
                    ox1 = min(p[0] for p in ob.polygon)
                    ox2 = max(p[0] for p in ob.polygon)
                    oy1 = min(p[1] for p in ob.polygon)
                    oy2 = max(p[1] for p in ob.polygon)
                    if not (x + w + gap < ox1 or ox2 + gap < x or
                            y + h + gap < oy1 or oy2 + gap < y):
                        valid = False
                        break
                if valid:
                    self.buildings.append(building)
                    break

        # Робот
        robot_x, robot_y = self.WIDTH // 2, self.HEIGHT // 2
        min_safe_distance = 80
        for attempt in range(200):
            test_x = float(self.np_random.uniform(150, 650))
            test_y = float(self.np_random.uniform(150, 450))
            too_close_to_building = False
            for b in self.buildings:
                if b.contains_point(test_x, test_y) or b.distance_to_point(test_x, test_y) < min_safe_distance:
                    too_close_to_building = True
                    break
            if too_close_to_building:
                continue
            margin = 50
            if test_x < margin or test_x > self.WIDTH - margin or test_y < margin or test_y > self.HEIGHT - margin:
                continue
            robot_x, robot_y = test_x, test_y
            break

        self.robot = Robot(robot_x, robot_y)
        self._prev_rx = self.robot.x
        self._prev_ry = self.robot.y

        self._stuck_x = self.robot.x
        self._stuck_y = self.robot.y
        self._stuck_steps = 0

        # Объекты
        self.people, self.cyclists, self.litters = [], [], []
        self.cars, self.places, self.trees = [], [], []
        colors = ['red', 'blue', 'green', 'yellow', 'purple']

        # Случайный старт маршрута из первых 3 точек
        base_route = list(self.WAYPOINTS[:cfg['wp']])
        n = len(base_route)
        start_idx = int(self.np_random.integers(0, min(3, n)))
        self.route = base_route[start_idx:] + base_route[:start_idx]
        self.wp_idx = 0
        self.robot.direction = float(self.np_random.uniform(0, 360))

        for (x, y) in self._parking_spots(self.NUM_CARS):
            self.cars.append(Car(x, y))

        place_types = ['скамейка', 'скамейка', 'турник', 'беседка']
        for _ in range(self.NUM_PLACES):
            spot = self._free_spot(50, 750, 50, 550, min_dist=45,
                                   allow_paths=False, allow_parking=False)
            if spot is not None:
                self.places.append(PublicPlace(spot[0], spot[1],
                                               str(self.np_random.choice(place_types))))

        tree_types = ['Ёлка', 'Дуб']
        for _ in range(self.NUM_TREES):
            spot = self._free_spot(50, 680, 50, 550, min_dist=50,
                                   allow_paths=False, allow_parking=False)
            if spot is not None:
                self.trees.append(Tree(spot[0], spot[1],
                                       str(self.np_random.choice(tree_types))))

        for _ in range(self.NUM_PEOPLE):
            spot = self._free_spot(100, 700, 100, 500, min_dist=30,
                                   allow_paths=True, allow_parking=False)
            if spot is not None:
                self.people.append(Person(spot[0], spot[1],
                                          str(self.np_random.choice(colors))))

        for _ in range(self.NUM_CYCLISTS):
            spot = self._free_spot(50, 750, self.BIKE_PATH_Y - 10,
                                   self.BIKE_PATH_Y + 10, min_dist=40,
                                   allow_paths=True, allow_parking=False)
            if spot is not None:
                direction = 1 if self.np_random.random() < 0.5 else -1
                self.cyclists.append(Cyclist(spot[0], spot[1], direction,
                                             str(self.np_random.choice(colors))))

        self._spawn_litter()
        self.initial_litters = max(1, len(self.litters))

        if self.fsm is not None:
            self.fsm.reset()

        self._update_sensors()
        if self.render_mode == 'human':
            self._render_frame()

        self._place_visits = {id(p): 0 for p in self.places}
        self._detected_litters = set()
        self._prev_fsm_state = None
        self._log(f"Новый эпизод: stage={self.stage}, зданий={len(self.buildings)}, "
                  f"людей={len(self.people)}, велосипедистов={len(self.cyclists)}, "
                  f"мусора={len(self.litters)}, робот=({self.robot.x:.0f}, {self.robot.y:.0f}) ")
        for l in self.litters:
            self._log(f"Мусор размещён в ({l.x:.0f}, {l.y:.0f})")
        self._log_world_events()

        return self._get_observation(), {}

    def set_reward_params(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
                print(f"Изменён параметр {key} = {value}")

    def _spawn_litter(self):
        for _ in range(self.NUM_LITTERS):
            placed = False
            for _ in range(60):
                if self.np_random.random() < 0.8:
                    if self.np_random.random() < 0.5:
                        bx = float(self.np_random.uniform(60, 740))
                        by = self.BIKE_PATH_Y + float(self.np_random.uniform(-20, 20))
                    else:
                        bx = float(self.np_random.uniform(60, 740))
                        by = float(self.np_random.uniform(492, 518))
                elif self.places:
                    place = self.places[int(self.np_random.integers(0, len(self.places)))]
                    ang = float(self.np_random.uniform(0, 2 * math.pi))
                    rad = float(self.np_random.uniform(20, 40))
                    bx = place.x + rad * math.cos(ang)
                    by = place.y + rad * math.sin(ang)
                else:
                    bx = float(self.np_random.uniform(60, 740))
                    by = self.BIKE_PATH_Y + float(self.np_random.uniform(-20, 20))
                x = max(30.0, min(self.WIDTH - 30.0, bx))
                y = max(30.0, min(self.HEIGHT - 30.0, by))
                if self._litter_spot_ok(x, y):
                    self.litters.append(Litter(x, y))
                    placed = True
                    break
            if placed:
                continue
            spot = self._free_spot(40, self.WIDTH - 40, 40, self.HEIGHT - 40,
                                   min_dist=14, allow_paths=True, allow_parking=False)
            if spot is not None and self._litter_spot_ok(spot[0], spot[1]):
                self.litters.append(Litter(spot[0], spot[1]))
            else:
                self._log("Мусор не размещён: свободное место не найдено")

    def _shaping_target(self):
        r = self.robot
        visible_litters = [l for l in self.litters if self._is_litter_visible(l)]
        if visible_litters:
            nearest = min(visible_litters, key=lambda l: math.hypot(l.x - r.x, l.y - r.y))
            return (nearest.x, nearest.y)
        if self.phase == 'route' and self.wp_idx < len(self.route):
            return self.route[self.wp_idx]
        if self.litters:
            nearest = min(self.litters, key=lambda l: math.hypot(l.x - r.x, l.y - r.y))
            return (nearest.x, nearest.y)
        return None

    def _get_observation(self):
        r = self.robot
        dir_rad = math.radians(r.direction)

        obs = []
        obs.append(math.sin(dir_rad))
        obs.append(math.cos(dir_rad))
        obs.extend(d / r.lidar_range for d in r.lidar_distances)

        if self.phase == 'route' and self.wp_idx < len(self.route):
            obs.extend(self._to_robot_frame(*self.route[self.wp_idx]))
        else:
            obs.extend([0.0, 0.0])

        visible_litters = [l for l in self.litters if self._is_litter_visible(l)]
        if visible_litters:
            nearest_litter = min(visible_litters, key=lambda l: math.hypot(l.x - r.x, l.y - r.y))
            obs.extend(self._to_robot_frame(nearest_litter.x, nearest_litter.y))
        else:
            obs.extend([0.0, 0.0])

        static_objects = self.cars + self.places + self.trees
        obs.extend(self._get_nearest_visible_by_type(static_objects))

        dynamic_objects = self.people + self.cyclists
        obs.extend(self._get_nearest_visible_by_type(dynamic_objects))

        obs.append(len(self.litters) / max(1, self.initial_litters))
        obs.append(self.wp_idx / max(1, len(self.route)))
        obs.append(1.0 if self.phase == 'route' else 0.0)

        obs = np.array(obs, dtype=np.float32)
        assert obs.shape[0] == self.OBS_SIZE, \
            f"Критическая ошибка: Размер наблюдения {obs.shape[0]} != {self.OBS_SIZE}"
        return obs

    def _try_collect_litter(self):
        r = self.robot
        collected = 0
        for l in list(self.litters):
            if self._is_litter_visible(l) and math.hypot(l.x - r.x, l.y - r.y) <= self.COLLECT_RADIUS:
                self.litters.remove(l)
                collected += 1
                self._log(f"Мусор собран в ({l.x:.0f}, {l.y:.0f}); осталось {len(self.litters)}")
        if collected:
            self.prev_target_dist = None
            self.prev_litter_dist = None
            self.stats['litter_collected'] += collected
        return collected

    def _is_object_visible_in_cameras(self, obj_x, obj_y):
        dx = obj_x - self.robot.x
        dy = obj_y - self.robot.y
        dist = math.hypot(dx, dy)
        if dist > self.robot.camera_range:
            return False
        angle_to_obj = math.degrees(math.atan2(dy, dx)) % 360
        for i in range(self.robot.num_cameras):
            cam_dir = (self.robot.direction + i * 360 / self.robot.num_cameras) % 360
            angle_diff = abs(angle_to_obj - cam_dir)
            angle_diff = min(angle_diff, 360 - angle_diff)
            if angle_diff <= self.robot.camera_angle / 2:
                return True
        return False

    def _get_nearest_visible_by_type(self, object_list):
        nearest = None
        min_dist = float('inf')
        for obj in object_list:
            if self._is_object_visible_in_cameras(obj.x, obj.y):
                dist = math.hypot(obj.x - self.robot.x, obj.y - self.robot.y)
                if dist < min_dist:
                    min_dist = dist
                    nearest = obj
        if nearest is not None:
            return self._to_robot_frame(nearest.x, nearest.y)
        return [0.0, 0.0]

    def _is_litter_visible(self, litter):
        r = self.robot
        dx = litter.x - r.x
        dy = litter.y - r.y
        dist = math.hypot(dx, dy)
        if dist > r.camera_range:
            return False
        angle_to_litter = math.degrees(math.atan2(dy, dx)) % 360
        for i in range(r.num_cameras):
            cam_dir = (r.direction + i * 360 / r.num_cameras) % 360
            angle_diff = abs(angle_to_litter - cam_dir)
            angle_diff = min(angle_diff, 360 - angle_diff)
            if angle_diff <= r.camera_angle / 2:
                if self._ray_intersects_building(r.x, r.y, litter.x, litter.y):
                    return False
                return True
        return False

    def _try_free_spot(self, x_lo, x_hi, y_lo, y_hi, min_dist,
                       allow_paths, allow_parking, max_attempts):
        taken = [(self.robot.x, self.robot.y)] + list(self.route)
        for group in (self.people, self.cyclists, self.litters,
                      self.cars, self.places, self.trees):
            for obj in group:
                taken.append((obj.x, obj.y))

        def zone_ok(x, y):
            if x < 30 or x > self.WIDTH - 30 or y < 30 or y > self.HEIGHT - 30:
                return False
            if not allow_paths and (abs(y - self.BIKE_PATH_Y) < 10 or 490 <= y <= 610):
                return False
            if not allow_parking and (700 <= x <= 800 and 400 <= y <= 550):
                return False
            for b in self.buildings:
                if b.contains_point(x, y) or b.distance_to_point(x, y) < 20:
                    return False
            return True

        def clearance(x, y):
            best = 1e9
            for tx, ty in taken:
                d = math.hypot(x - tx, y - ty)
                if d < best:
                    best = d
            return best

        for _ in range(max_attempts):
            x = float(self.np_random.uniform(x_lo, x_hi))
            y = float(self.np_random.uniform(y_lo, y_hi))
            if zone_ok(x, y) and clearance(x, y) >= min_dist:
                return x, y

        best, best_c = None, -1.0
        step = 8.0
        yy = float(y_lo)
        while yy <= y_hi:
            xx = float(x_lo)
            while xx <= x_hi:
                if zone_ok(xx, yy):
                    c = clearance(xx, yy)
                    if c > best_c:
                        best_c, best = c, (xx, yy)
                xx += step
            yy += step
        if best is not None and best_c >= min_dist:
            return best
        return None

    def _free_spot(self, x_lo, x_hi, y_lo, y_hi, min_dist=20,
                   allow_paths=False, allow_parking=False, max_attempts=200):
        spot = self._try_free_spot(x_lo, x_hi, y_lo, y_hi, min_dist,
                                   allow_paths, allow_parking, max_attempts)
        if spot is None:
            spot = self._try_free_spot(40, self.WIDTH - 40, 40, self.HEIGHT - 40,
                                       min_dist, allow_paths, allow_parking, 300)
        if spot is None:
            spot = self._try_free_spot(40, self.WIDTH - 40, 40, self.HEIGHT - 40,
                                       max(12.0, min_dist * 0.6),
                                       allow_paths, allow_parking, 300)
        return spot

    def _parking_spots(self, count):
        slots = []
        for y in (420.0, 465.0, 510.0, 545.0):
            for x in (725.0, 760.0):
                if len(slots) >= count:
                    return slots
                if any(math.hypot(x - sx, y - sy) < 45 for sx, sy in slots):
                    continue
                if any(math.hypot(x - wx, y - wy) < 45 for wx, wy in self.route):
                    continue
                bad = False
                for b in self.buildings:
                    if b.contains_point(x, y) or b.distance_to_point(x, y) < 30:
                        bad = True
                        break
                if bad:
                    continue
                jx = float(self.np_random.uniform(-6, 6))
                jy = float(self.np_random.uniform(-6, 6))
                slots.append((x + jx, y + jy))
        return slots

    def _litter_spot_ok(self, x, y):
        P = GlobalPathPlanner
        keep = P.HARD_CLEAR - self.LITTER_OBJ_MARGIN

        edge = self.FENCE_MARGIN + keep
        if x < edge or x > self.WIDTH - edge or y < edge or y > self.HEIGHT - edge:
            return False
        for b in self.buildings:
            if b.contains_point(x, y) or b.distance_to_point(x, y) < P.HARD_CLEAR + 2.0:
                return False
        if math.hypot(x - self.robot.x, y - self.robot.y) < self.COLLECT_RADIUS:
            return False

        static = ([(o, P.CAR_R) for o in self.cars]
                  + [(o, P.PLACE_R) for o in self.places]
                  + [(o, P.TREE_R) for o in self.trees])
        for obj, r in static:
            if math.hypot(x - obj.x, y - obj.y) < r + keep:
                return False

        dyn_clear = 2 * LIDAR_RADII['person'] + 2.0
        for obj in self.people + self.cyclists:
            if math.hypot(x - obj.x, y - obj.y) < dyn_clear:
                return False
        lit_clear = 2 * LIDAR_RADII['litter'] + 4.0
        for obj in self.litters:
            if math.hypot(x - obj.x, y - obj.y) < lit_clear:
                return False
        return True

    def _blocking_collision(self):
        r = self.robot
        # Забор
        if (r.x <= self.FENCE_MARGIN or r.x >= self.WIDTH - self.FENCE_MARGIN
                or r.y <= self.FENCE_MARGIN or r.y >= self.HEIGHT - self.FENCE_MARGIN):
            return 'fence'
        # Здания
        for b in self.buildings:
            if b.contains_point(r.x, r.y) or b.distance_to_point(r.x, r.y) < self.ROBOT_RADIUS:
                return 'static'
        # Статические объекты
        for o in self.cars + self.places + self.trees:
            if math.hypot(r.x - o.x, r.y - o.y) < self.COLLISION_RADIUS + 6:
                return 'static'
        return None

    def _dynamic_hit(self):
        r = self.robot
        return any(math.hypot(r.x - o.x, r.y - o.y) < self.COLLISION_RADIUS
                   for o in self.people + self.cyclists)

    def step(self, action):
        self.step_count += 1
        r = self.robot

        static_obstacles = self.cars + self.places + self.trees

        robot_obstacle = None
        if self.fsm is not None:
            is_frozen = self.fsm.current_state == self.fsm.STATE_FREEZE
            is_emergency = self.fsm.movement.current_mode == self.fsm.movement.MODE_EMERGENCY
            is_recovery = self.fsm.current_state == self.fsm.STATE_RECOVERY
            if is_frozen or is_emergency or is_recovery:
                robot_obstacle = self.robot
            if is_emergency:
                self.emergency_ticks += 1

        for p in self.people:
            p.move(obstacles=static_obstacles, buildings=self.buildings,
                   places=self.places, robot=robot_obstacle)
        for c in self.cyclists:
            c.move(self.BIKE_PATH_Y, buildings=self.buildings, robot=self.robot)

        # Обновляем сенсоры ДО принятия решения
        self._update_sensors()

        if self.fsm is not None and self.fsm_enabled:
            linear_vel_m_s, angular_vel_rad_s = self.fsm.get_action(
                self._get_observation(), action
            )
        else:
            linear_vel_m_s = (float(action[0]) + 1.0) / 2.0 * self.MAX_LINEAR_SPEED
            angular_vel_rad_s = float(action[1]) * self.MAX_ANGULAR_SPEED

        # Запоминаем позицию ДО движения
        prev_x, prev_y = r.x, r.y

        # Применяем скорость
        linear_vel_pix_per_tick = (linear_vel_m_s * self.PIXELS_PER_METER) / TICK_RATE
        angular_vel_deg_per_tick = math.degrees(angular_vel_rad_s) / TICK_RATE
        r.apply_velocity(linear_vel_pix_per_tick, angular_vel_deg_per_tick)

        # Проверяем блокирующую коллизию
        block = self._blocking_collision()
        if block:
            # Откатываем позицию
            r.x, r.y = prev_x, prev_y
            if self.fsm is not None:
                self.fsm.movement.hard_stop()

        self.stats['distance_traveled'] += math.hypot(r.x - prev_x, r.y - prev_y)

        # Обновляем сенсоры после движения
        self._update_sensors()

        self._log_world_events()
        if self.fsm is not None and self.fsm.current_state != self._prev_fsm_state:
            self._log(f"FSM: {self._prev_fsm_state} - {self.fsm.current_state}, "
                      f"шаг {self.step_count}, ({r.x:.0f}, {r.y:.0f})")
            self._prev_fsm_state = self.fsm.current_state

        # Награды
        terminated = False
        reward = self.R_STEP

        # Детектор застревания
        self._stuck_steps += 1
        if self._stuck_steps >= int(2.0 * TICK_RATE):
            moved = math.hypot(r.x - self._stuck_x, r.y - self._stuck_y)
            if moved < 10.0:
                reward -= 10.0
            self._stuck_x, self._stuck_y = r.x, r.y
            self._stuck_steps = 0

        # Сбор мусора
        collected = self._try_collect_litter()
        if collected:
            reward += self.R_LITTER * collected
            self.prev_target_dist = None
            self.prev_litter_dist = None

        # прогресс к цели
        target = self._shaping_target()
        if target is not None:
            dist = math.hypot(r.x - target[0], r.y - target[1])
            if self.prev_target_dist is not None:
                reward += self.R_PROGRESS * (self.prev_target_dist - dist)
            self.prev_target_dist = dist

        # прогресс к ближайшему мусору
        if self.litters and self.phase == 'route':
            nearest_litter = min(self.litters,
                                 key=lambda l: math.hypot(l.x - r.x, l.y - r.y))
            dist_to_litter = math.hypot(r.x - nearest_litter.x, r.y - nearest_litter.y)
            if dist_to_litter < 80:
                if self.prev_litter_dist is not None:
                    reward += 0.4 * (self.prev_litter_dist - dist_to_litter)
                self.prev_litter_dist = dist_to_litter
            else:
                self.prev_litter_dist = None

        # Достижение waypoint
        if self.phase == 'route' and self.wp_idx < len(self.route):
            wp_x, wp_y = self.route[self.wp_idx]
            if math.hypot(r.x - wp_x, r.y - wp_y) <= self.waypoint_radius:
                reward += self.R_WAYPOINT
                self.wp_idx += 1
                self.stats['waypoints_completed'] += 1
                self._log(f"Достигнута контрольная точка {self.wp_idx}/{len(self.route)} "
                          f"в ({wp_x:.0f}, {wp_y:.0f})")
                self.prev_target_dist = None
                if self.wp_idx >= len(self.route):
                    reward += self.R_ROUTE_DONE
                    self.phase = 'cleanup'

        # Завершение эпизода
        if self.phase == 'cleanup' and not self.litters:
            reward += self.R_ALL_LITTER
            terminated = True

        # Столкновения
        if self.collision_cd > 0:
            self.collision_cd -= 1

        hit = block if block else ('dynamic' if self._dynamic_hit() else None)
        if hit and self.collision_cd == 0:
            self._log(f"Столкновение ({hit}) в ({r.x:.0f}, {r.y:.0f}), шаг {self.step_count}")
            if hit == 'dynamic':
                reward += self.R_COLLISION_DYNAMIC
                self.stats['collisions_dynamic'] += 1
                self.collision_cd = int(1.35 * TICK_RATE)
            else:
                reward += self.R_COLLISION_STATIC
                self.stats['collisions_static'] += 1
                self.collision_cd = int(2.7 * TICK_RATE)
            if self.fsm is not None:
                self.fsm.trigger_recovery()

        # Штраф за близость к границам
        margin = 45.0
        dist_to_edge = min(r.x, self.WIDTH - r.x, r.y, self.HEIGHT - r.y)
        if dist_to_edge < margin:
            reward -= (margin - dist_to_edge) * 0.15

        if self.boundary_cd > 0:
            self.boundary_cd -= 1
        if dist_to_edge <= 12 and self.boundary_cd == 0:
            reward += self.R_BOUNDARY
            self.boundary_cd = int(1.7 * TICK_RATE)

        self.stats['total_reward'] += reward

        truncated = self.step_count >= self.max_steps

        info = {
            'phase': self.phase,
            'wp_idx': self.wp_idx,
            'litters_left': len(self.litters),
            'success': terminated and self.phase == 'cleanup' and not self.litters,
        }
        if self.fsm is not None:
            info['fsm_state'] = self.fsm.current_state
            info['movement_mode'] = self.fsm.movement.current_mode
            info['linear_vel'] = self.fsm.movement.current_linear_vel
            info['angular_vel'] = self.fsm.movement.current_angular_vel
            info['recoveries'] = getattr(self.fsm, 'recovery_count', 0)
            info['emergency_ticks'] = self.emergency_ticks
            planner = getattr(self.fsm, 'planner', None)
            path = getattr(self.fsm, 'path', None)
            info['path_len'] = getattr(planner, 'last_path_len', 0.0) if planner else 0.0
            info['path_points'] = len(path) if path else 0
            if info['recoveries'] != self._last_recovery_count:
                self._last_recovery_count = info['recoveries']
                self._log(f"RECOVERY #{info['recoveries']} в ({r.x:.0f}, {r.y:.0f}), "
                          f"состояние {self.fsm.current_state}, wp={self.wp_idx}")

        if self.render_mode == 'human':
            self._render_frame()

        return self._get_observation(), reward, terminated, truncated, info

    def _update_sensors(self):
        obstacles = build_lidar_obstacles(
            self.people, self.cyclists, self.litters,
            self.cars, self.places, self.trees)
        self.robot.update_lidar(obstacles, buildings=self.buildings)

    def _log(self, message):
        if self.log_enabled:
            log_event(message)

    def _log_world_events(self):
        for pl in self.places:
            key = id(pl)
            seen = self._place_visits.get(key, 0)
            if len(pl.visitor_log) > seen:
                for color in pl.visitor_log[seen:]:
                    self._log(f"Посетитель: человек '{color}' в месте '{pl.type}' "
                              f"({pl.x:.0f}, {pl.y:.0f}); всего посещений: {len(pl.visitor_log)}")
                self._place_visits[key] = len(pl.visitor_log)
        for l in self.litters:
            if id(l) not in self._detected_litters and self._is_litter_visible(l):
                self._detected_litters.add(id(l))
                l.detected = True
                d = math.hypot(l.x - self.robot.x, l.y - self.robot.y)
                self._log(f"Обнаружен мусор в ({l.x:.0f}, {l.y:.0f}), дистанция {d:.0f} px")

    def _current_target(self):
        if self.phase == 'route' and self.wp_idx < len(self.route):
            return self.route[self.wp_idx]
        if self.litters:
            nearest = min(self.litters,
                          key=lambda l: math.hypot(l.x - self.robot.x, l.y - self.robot.y))
            return (nearest.x, nearest.y)
        return None

    def _ray_intersects_building(self, x1, y1, x2, y2):
        for building in self.buildings:
            n = len(building.polygon)
            for i in range(n):
                bx1, by1 = building.polygon[i]
                bx2, by2 = building.polygon[(i + 1) % n]
                if self._segments_intersect(x1, y1, x2, y2, bx1, by1, bx2, by2):
                    return True
        return False

    def _segments_intersect(self, x1, y1, x2, y2, x3, y3, x4, y4):
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-6:
            return False
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
        return 0 <= t <= 1 and 0 <= u <= 1

    def _to_robot_frame(self, tx, ty):
        r = self.robot
        dx, dy = tx - r.x, ty - r.y
        dir_rad = math.radians(r.direction)
        local_x = dx * math.cos(dir_rad) + dy * math.sin(dir_rad)
        local_y = -dx * math.sin(dir_rad) + dy * math.cos(dir_rad)
        norm = math.hypot(self.WIDTH, self.HEIGHT)
        return [float(np.clip(local_x / norm, -1.0, 1.0)),
                float(np.clip(local_y / norm, -1.0, 1.0))]

    def render(self):
        if self.render_mode == 'human':
            self._render_frame()

    def _render_frame(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont('arial', 16)

        self.screen.fill((48, 194, 107))
        pygame.draw.line(self.screen, (150, 150, 150),
                         (0, self.BIKE_PATH_Y), (self.WIDTH, self.BIKE_PATH_Y), 12)
        pygame.draw.rect(self.screen, (202, 204, 206), (0, 500, 500, 16))
        pygame.draw.rect(self.screen, (202, 204, 206), (500, 500, 16, 100))
        pygame.draw.rect(self.screen, (126, 137, 148), (700, 400, 100, 150))
        pygame.draw.rect(self.screen, (155, 94, 64), (0, 0, self.WIDTH, self.HEIGHT), 6)

        for i, (wx, wy) in enumerate(self.route):
            if self.phase == 'route' and i == self.wp_idx:
                pygame.draw.circle(self.screen, (255, 0, 0), (wx, wy), 10, 2)
            elif self.phase == 'route' and i > self.wp_idx:
                pygame.draw.circle(self.screen, (0, 0, 255), (wx, wy), 7, 1)

        for obj in self.litters:
            obj.draw(self.screen, self.robot, self.show_all_objects)
        for obj in self.cars:
            obj.draw(self.screen, self.robot, self.show_all_objects)
        for obj in self.places:
            obj.draw(self.screen, self.robot, self.show_all_objects)
        for building in self.buildings:
            building.draw(self.screen)
        for p in self.people:
            p.draw(self.screen, self.robot, self.show_all_objects)
        for c in self.cyclists:
            c.draw(self.screen, self.robot, self.show_all_objects)
        self.robot.draw(self.screen)

        # маршрут A*
        path = getattr(self.fsm, 'path', None) if self.fsm else None
        if path and len(path) >= 2:
            pts = [(int(x), int(y)) for x, y in path]
            surface = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
            pygame.draw.lines(surface, (0, 255, 255, 100), False, pts, 2)
            for p in pts:
                pygame.draw.circle(surface, (0, 200, 255, 100), p, 3)
            self.screen.blit(surface, (0, 0))

        # деревья отрисовываем поверх всех объектов
        for obj in sorted(self.trees, key=lambda t: t.y):
            obj.draw(self.screen, self.robot, self.show_all_objects)

        # HUD
        mode_names = {1: 'CRUISE', 2: 'SLOWDOWN', 3: 'EMERGENCY'}
        mode_str = mode_names.get(self.fsm.movement.current_mode, '?') if self.fsm else '?'
        state_str = self.fsm.current_state if self.fsm else '-'
        rec = getattr(self.fsm, 'recovery_count', 0) if self.fsm else 0
        hud1 = (f"Фаза: {self.phase} | Точка: {self.wp_idx}/{len(self.route)} | "
                f"Мусор: {len(self.litters)} | Шаг: {self.step_count}/{self.max_steps}")
        view = "Весь мир" if self.show_all_objects else "Датчики"
        hud2 = (f"FSM: {state_str} | Режим: {mode_str} | "
                f"Recovery: {rec} | Обзор: {view}")
        self.screen.blit(self.font.render(hud1, True, (255, 255, 255)), (12, 12))
        self.screen.blit(self.font.render(hud2, True, (255, 255, 0)), (12, 32))
        pygame.display.flip()
        self.clock.tick(self.metadata['render_fps'])

    def close(self):
        if hasattr(self, 'logger'):
            self.logger.close()
        if self.screen is not None:
            pygame.quit()
            self.screen = None


if __name__ == '__main__':
    env = RobotEnvWaypoints(render_mode='human', stage=2)
    obs, _ = env.reset(seed=52)
    print(f"Размер наблюдения: {obs.shape}")
    print("ESC/Q - выход | R - новый эпизод | P - пауза | E - обзор")

    running = True
    paused = False
    episode = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key == pygame.K_e:
                    env.show_all_objects = not env.show_all_objects
                    env._log(f"Режим отображения: "
                             f"{'Весь мир' if env.show_all_objects else 'Датчики'}")

        if paused:
            pygame.time.wait(16)
            continue

        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

        if terminated or truncated:
            episode += 1
            rec = getattr(env.fsm, 'recovery_count', 0) if env.fsm else 0
            print(f"Эпизод {episode}: wp={env.wp_idx}/{len(env.route)}, "
                  f"мусор={len(env.litters)}, recovery={rec}, "
                  f"EMG={env.emergency_ticks}, шагов={env.step_count}, "
                  f"коллизии стат/дин={env.stats['collisions_static']}/"
                  f"{env.stats['collisions_dynamic']}, "
                  f"путь={env.stats['distance_traveled']:.0f}px, "
                  f"reward={env.stats['total_reward']:.1f} ---")
            env._log(f"Итог эпизода {episode}: wp={env.wp_idx}/{len(env.route)}, "
                     f"мусор={len(env.litters)}, recovery={rec}, EMG={env.emergency_ticks}, "
                     f"шагов={env.step_count}, путь={env.stats['distance_traveled']:.0f}px, "
                     f"коллизии={env.stats['collisions_static']}/{env.stats['collisions_dynamic']}, "
                     f"награда={env.stats['total_reward']:.1f}")
            obs, _ = env.reset()

    env.close()


def make_env(stage=1, env_kwargs=None, reward_kwargs=None, fsm_enabled=True):
    return RobotEnvWaypoints(render_mode=None, stage=stage,
                             env_kwargs=env_kwargs, reward_kwargs=reward_kwargs,
                             fsm_enabled=fsm_enabled)
