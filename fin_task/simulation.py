import pygame
import random
import math
from datetime import datetime

LIDAR_RADII = {
    'person': 6.0,
    'cyclist': 6.0,
    'litter': 5.0,
    'car': 14.0,
    'place': 10.0,
    'tree': 5.0,
}
LOG_FILENAME = "simulation.log"
TICK_RATE = 60
MOVE_SCALE = 30.0 / TICK_RATE

class Robot:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.waypoints = [(100, 100), (700, 100), (700, 500), (100, 500), (400, 300), (100, 500)]
        self.current_wp = 0
        self.speed = 2
        self.direction = 0

        self.lidar_range = 300
        self.num_rays = 72
        self.lidar_distances = [self.lidar_range] * self.num_rays
        self.lidar_types = [None] * self.num_rays
        self.num_cameras = 4
        self.camera_range = 150
        self.camera_angle = 90

        self.seen_cyclist_colors = set()
        self.cyclist_count = 0
        self.litter_count = 0
        self.car_count = 0
        self.fence_break_count = 0
        self.tree_count = 0
        self.litter_collected = 0
        self.place_count = 0

        self.following_target = False
        self.target = None
        self.target_type = None
        self.target_mix = 0.3

        self.avoid_steps = 0
        self.avoid_angle = 0

        self.manual_mode = False

        self.waypoint_timeout = 1200

    def clamp_position(self):
        self.x = max(10, min(790, self.x))
        self.y = max(10, min(590, self.y))

    def apply_velocity(self, linear_vel, angular_vel_deg):
        self.direction = (self.direction + angular_vel_deg) % 360
        rad = math.radians(self.direction)
        self.x += linear_vel * math.cos(rad)
        self.y += linear_vel * math.sin(rad)
        self.clamp_position()

    def person_in_lidar(self, px, py, radius=6):
        dx, dy = px - self.x, py - self.y
        dist = math.hypot(dx, dy)
        if dist - radius > self.lidar_range:
            return False
        if dist <= radius:
            return True
        ang = math.atan2(dy, dx)
        base = math.radians(self.direction)
        step = 2 * math.pi / self.num_rays
        half = math.asin(min(1.0, radius / dist)) + step * 0.5
        for i in range(self.num_rays):
            a = base + i * step
            diff = abs((a - ang + math.pi) % (2 * math.pi) - math.pi)
            if diff <= half and self.lidar_distances[i] >= dist - radius - 1e-6:
                return True
        return False

    def cast_ray(self, angle_rad, obstacles, buildings=None):
        dx = math.cos(angle_rad)
        dy = math.sin(angle_rad)
        min_dist = self.lidar_range
        hit_type = None

        for (ox, oy, R, otype) in obstacles:
            ocx = self.x - ox
            ocy = self.y - oy
            b = ocx * dx + ocy * dy
            c = ocx * ocx + ocy * ocy - R * R
            disc = b * b - c
            if disc < 0:
                continue
            sq = math.sqrt(disc)
            t1 = -b - sq
            t2 = -b + sq
            if t1 >= 0:
                t = t1
            elif t2 >= 0:
                t = 0.0
            else:
                continue
            if t < min_dist:
                min_dist = t
                hit_type = otype

        if buildings:
            for building in buildings:
                dist, btype = building.ray_intersects(self.x, self.y, dx, dy, min_dist)
                if dist < min_dist:
                    min_dist = dist
                    hit_type = btype

        return min_dist, hit_type

    def update_lidar(self, obstacles, buildings=None, world_width=800, world_height=600, fence_margin=8.0,
                     clamp_fence=True):
        base = math.radians(self.direction)
        step = math.radians(360 / self.num_rays)
        for i in range(self.num_rays):
            angle = base + i * step
            d, t = self.cast_ray(angle, obstacles, buildings)
            if clamp_fence:
                dx, dy = math.cos(angle), math.sin(angle)
                tf = float('inf')
                if dx > 1e-6:
                    tf = min(tf, (world_width - fence_margin - self.x) / dx)
                elif dx < -1e-6:
                    tf = min(tf, (fence_margin - self.x) / dx)
                if dy > 1e-6:
                    tf = min(tf, (world_height - fence_margin - self.y) / dy)
                elif dy < -1e-6:
                    tf = min(tf, (fence_margin - self.y) / dy)
                if tf < d:
                    d = tf
                    t = 'fence'
            self.lidar_distances[i] = d
            self.lidar_types[i] = t

    def object_in_cam(self, ox, oy):
        dx = ox - self.x
        dy = oy - self.y
        dist = math.hypot(dx, dy)
        if dist > self.camera_range:
            return False
        angle_to_point = math.degrees(math.atan2(dy, dx)) % 360
        for i in range(self.num_cameras):
            cam_dir = (self.direction + i * 360 / self.num_cameras) % 360
            angle_diff = abs(angle_to_point - cam_dir)
            angle_diff = min(angle_diff, 360 - angle_diff)
            if angle_diff <= self.camera_angle / 2:
                return True
        return False

    def draw(self, screen):
        type_colors = {
            'person': (255, 60, 60),
            'cyclist': (255, 140, 0),
            'litter': (120, 255, 120),
            'car': (160, 160, 255),
            'place': (255, 255, 120),
            'tree': (60, 200, 60),
            'fence': (155, 94, 64),
            'building': (100, 100, 100),
            None: (80, 255, 80),
        }
        base = math.radians(self.direction)
        for i in range(self.num_rays):
            angle = base + math.radians(i * 360 / self.num_rays)
            d = self.lidar_distances[i]
            t = self.lidar_types[i] if i < len(self.lidar_types) else None
            color = type_colors.get(t, (80, 255, 80))
            end_x = self.x + d * math.cos(angle)
            end_y = self.y + d * math.sin(angle)
            pygame.draw.line(screen, color, (self.x, self.y), (end_x, end_y), 1)
            if d < self.lidar_range:
                pygame.draw.circle(screen, color, (int(end_x), int(end_y)), 2)
        for i in range(self.num_cameras):
            cam_dir = self.direction + i * 360 / self.num_cameras
            left_angle = math.radians(cam_dir - self.camera_angle / 2)
            right_angle = math.radians(cam_dir + self.camera_angle / 2)
            far_left = (self.x + self.camera_range * math.cos(left_angle),
                        self.y + self.camera_range * math.sin(left_angle))
            far_right = (self.x + self.camera_range * math.cos(right_angle),
                         self.y + self.camera_range * math.sin(right_angle))
            pygame.draw.line(screen, (80, 80, 255), (self.x, self.y), far_left, 1)
            pygame.draw.line(screen, (80, 80, 255), (self.x, self.y), far_right, 1)
            arc_points = []
            for s in range(16):
                ang = left_angle + (right_angle - left_angle) * s / 15
                arc_points.append((self.x + self.camera_range * math.cos(ang),
                                   self.y + self.camera_range * math.sin(ang)))
            pygame.draw.lines(screen, (80, 80, 255), False, arc_points, 1)
        body = pygame.Surface((34, 18), pygame.SRCALPHA)
        pygame.draw.rect(body, (255, 220, 0), (0, 0, 26, 18), 2)
        pygame.draw.rect(body, (255, 255, 255), (9, 5, 8, 8), 0)
        pygame.draw.polygon(body, (255, 120, 0), [(26, 4), (26, 14), (33, 9)])
        rotated = pygame.transform.rotate(body, -self.direction)
        screen.blit(rotated, rotated.get_rect(center=(int(self.x), int(self.y))))


class Person:
    def __init__(self, x, y, color):
        self.x = x
        self.y = y
        self.prev_x = x
        self.prev_y = y
        self.color = color
        self.outer_radius = 10
        self.inner_radius = 5
        self.state = 'wandering'
        self.rest_timer = 0
        self.rest_duration = random.randint(int(6 * TICK_RATE), int(12 * TICK_RATE))
        self.cooldown_timer = 0
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(0.8, 1.2)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed

    def move(self, obstacles=None, buildings=None, places=None, robot=None):
        self.prev_x, self.prev_y = self.x, self.y
        if self.state == 'resting':
            self.rest_timer += 1
            if self.rest_timer >= self.rest_duration:
                self.state = 'wandering'
                self.rest_timer = 0
                self.cooldown_timer = int(4 * TICK_RATE)
                angle = random.uniform(0, 2 * math.pi)
                speed = random.uniform(0.8, 1.2)
                self.vx = math.cos(angle) * speed
                self.vy = math.sin(angle) * speed
            return
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1
        if places and self.cooldown_timer == 0:
            for place in places:
                if math.hypot(self.x - place.x, self.y - place.y) < 15:
                    self.state = 'resting'
                    self.rest_timer = 0
                    place.visitor_count += 1
                    place.color_seen.add(self.color)
                    place.visitor_log.append(self.color)
                    return
        if buildings:
            for building in buildings:
                dist = building.distance_to_point(self.x, self.y)
                if dist < 15:
                    min_dist = float('inf')
                    nearest_x, nearest_y = self.x, self.y
                    for i in range(len(building.polygon)):
                        x1, y1 = building.polygon[i]
                        x2, y2 = building.polygon[(i + 1) % len(building.polygon)]
                        dx, dy = x2 - x1, y2 - y1
                        if dx == 0 and dy == 0:
                            continue
                        t = max(0, min(1, ((self.x - x1) * dx + (self.y - y1) * dy) / (dx * dx + dy * dy)))
                        proj_x, proj_y = x1 + t * dx, y1 + t * dy
                        d = math.hypot(self.x - proj_x, self.y - proj_y)
                        if d < min_dist:
                            min_dist, nearest_x, nearest_y = d, proj_x, proj_y
                    if min_dist > 0:
                        push = (15 - min_dist) / 15 * 2.0
                        self.vx += ((self.x - nearest_x) / min_dist) * push
                        self.vy += ((self.y - nearest_y) / min_dist) * push
        if obstacles:
            for obj in obstacles:
                dist = math.hypot(self.x - obj.x, self.y - obj.y)
                if 0 < dist < 15:
                    push = (15 - dist) / 15 * 1.2
                    self.vx += ((self.x - obj.x) / dist) * push
                    self.vy += ((self.y - obj.y) / dist) * push
        if robot is not None:
            dist = math.hypot(self.x - robot.x, self.y - robot.y)
            if 0 < dist < 20:
                push = (20 - dist) / 20 * 2.0
                self.vx += ((self.x - robot.x) / dist) * push
                self.vy += ((self.y - robot.y) / dist) * push
        speed = math.hypot(self.vx, self.vy)
        if speed > 1.5:
            self.vx, self.vy = self.vx / speed * 1.5, self.vy / speed * 1.5
        self.x += self.vx * MOVE_SCALE
        self.y += self.vy * MOVE_SCALE
        body = 10
        if self.x < body: self.x, self.vx = body, -self.vx
        if self.x > 800 - body: self.x, self.vx = 800 - body, -self.vx
        if self.y < body: self.y, self.vy = body, -self.vy
        if self.y > 600 - body: self.y, self.vy = 600 - body, -self.vy

    def draw(self, screen, robot, show_all_people):
        in_cam = robot.object_in_cam(self.x, self.y)
        if show_all_people:
            color = self.color
        else:
            in_lidar = robot.person_in_lidar(self.x, self.y, radius=LIDAR_RADII['person'])
            if not (in_lidar or in_cam):
                return
            color = self.color if in_cam else (150, 150, 150)
        points = []
        for i in range(10):
            angle = math.radians(i * 36 - 90)
            r = self.outer_radius if i % 2 == 0 else self.inner_radius
            points.append((self.x + r * math.cos(angle), self.y + r * math.sin(angle)))
        pygame.draw.polygon(screen, color, points, 0)
        pygame.draw.polygon(screen, (0, 0, 0), points, 1)
        if self.state == 'resting' and (show_all_people or in_cam):
            pygame.draw.circle(screen, (255, 255, 0), (int(self.x), int(self.y - 15)), 3)

class Cyclist:
    def __init__(self, x, y, direction, color):
        self.x = x
        self.y = y
        self.direction = direction
        self.speed = 2.5
        self.color = color
        self.stopped = False
        self.stop_timer = 0
        self.prev_x = x
        self.prev_y = y
        self.stopped_for_robot = False
        self.robot_stop_distance = 0.0
        self.ROBOT_SAFE_DISTANCE = 50.0

    def move(self, bike_path_y, buildings=None, min_x=50, max_x=750, robot=None):
        if robot is not None:
            dist = math.hypot(self.x - robot.x, self.y - robot.y)
            robot_on_path = abs(robot.y - bike_path_y) < 15

            if self.stopped_for_robot:
                if dist >= self.ROBOT_SAFE_DISTANCE:
                    self.stopped_for_robot = False
                    self.stopped = False
                    self.stop_timer = 0
                else:
                    return
            else:
                if robot_on_path and dist < 30:
                    self.stopped = True
                    self.stopped_for_robot = True
                    self.robot_stop_distance = dist
                    self.stop_timer = int(2 * TICK_RATE)
                    return
        else:
            if self.stopped_for_robot:
                self.stopped_for_robot = False
                self.stopped = False
                self.stop_timer = 0

        if self.stopped:
            self.stop_timer -= 1
            if self.stop_timer <= 0:
                self.stopped = False
            return

        if buildings:
            for building in buildings:
                dist = building.distance_to_point(self.x, self.y)
                if dist < 20:
                    self.direction = -self.direction
                    break

        self.x += self.direction * self.speed * MOVE_SCALE
        if self.x < min_x:
            self.x = min_x
            self.direction = 1
        elif self.x > max_x:
            self.x = max_x
            self.direction = -1

    def draw(self, screen, robot, show_all_cyclists):
        if show_all_cyclists:
            color = self.color
        else:
            in_lidar = robot.person_in_lidar(self.x, self.y, radius=LIDAR_RADII['cyclist'])
            in_cam = robot.object_in_cam(self.x, self.y)
            if not (in_lidar or in_cam):
                return
            color = self.color if in_cam else (150, 150, 150)
        if self.direction == 1:
            angle = 0
        else:
            angle = math.pi
        points = []
        size = 10
        for i in range(3):
            a = angle + math.radians(i * 120 - 90)
            px = self.x + size * math.cos(a)
            py = self.y + size * math.sin(a)
            points.append((px, py))
        pygame.draw.polygon(screen, color, points, 0)
        pygame.draw.polygon(screen, (0, 0, 0), points, 1)


class Litter:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.counted = False
        self.detected = False

    def draw(self, screen, robot, show_all_litters):
        if show_all_litters or self.counted:
            is_visible = True
        else:
            is_visible = robot.object_in_cam(self.x, self.y)
        if not is_visible:
            return

        w = 12
        h = 7
        left = self.x - w // 2
        top = self.y - h // 2
        rope_x = left + w - 2
        rope_y = self.y

        pygame.draw.rect(screen, (255, 215, 0), (left - 2, top - 2, w + 4, h + 4), 2, border_radius=4)
        pygame.draw.circle(screen, (255, 215, 0), (rope_x, rope_y), 4, 2)
        pygame.draw.rect(screen, (120, 120, 120), (left, top, w, h), border_radius=4)
        pygame.draw.rect(screen, (60, 60, 60), (left, top, w, h), 1, border_radius=4)
        pygame.draw.circle(screen, (150, 150, 150), (rope_x, rope_y), 3, 0)
        pygame.draw.circle(screen, (80, 80, 80), (rope_x, rope_y), 3, 1)
        pygame.draw.line(screen, (150, 150, 150), (rope_x, rope_y), (rope_x + 3, rope_y - 2), 2)
        pygame.draw.line(screen, (150, 150, 150), (rope_x, rope_y), (rope_x + 3, rope_y + 2), 2)

class Car:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.counted = False

    def draw(self, screen, robot, show_all_cars):
        if show_all_cars or self.counted:
            pass
        else:
            in_lidar = robot.person_in_lidar(self.x, self.y, radius=LIDAR_RADII['car'])
            in_cam = robot.object_in_cam(self.x, self.y)
            if not (in_lidar or in_cam):
                return

        w = 40
        h = 20
        left = int(self.x - w // 2)
        top = int(self.y - h // 2)
        pygame.draw.rect(screen, (180, 180, 200), (left, top, w, h), border_radius=3)
        pygame.draw.rect(screen, (80, 80, 100), (left, top, w, h), 1, border_radius=3)
        for x_off in (left + 5, left + w - 5):
            pygame.draw.circle(screen, (40, 40, 50), (x_off, top + h - 2), 3)
            pygame.draw.circle(screen, (40, 40, 50), (x_off, top + 1), 3)
        pygame.draw.circle(screen, (255, 200, 100), (left + 2, top + h // 2 - 1), 1)
        pygame.draw.circle(screen, (255, 200, 100), (left + 2, top + h // 2 + 1), 1)


class PublicPlace:
    def __init__(self, x, y, place_type):
        self.x = x
        self.y = y
        self.type = place_type
        self.radius = 40
        self.visitor_count = 0
        self.color_seen = set()
        self.visitor_log = []
        self.counted = False

    def draw(self, screen, robot, show_all_public_places):
        if show_all_public_places or self.counted:
            pass
        else:
            in_lidar = robot.person_in_lidar(self.x, self.y, radius=LIDAR_RADII['place'])
            in_cam = robot.object_in_cam(self.x, self.y)
            if not (in_lidar or in_cam):
                return

        if self.type == 'скамейка':
            w = 25
            h = 15
            left = self.x - w // 2
            top = self.y - h // 2
            pygame.draw.rect(screen, (139, 69, 19), (left, top, w, h), 2)
            pygame.draw.line(screen, (139, 69, 19), (left + 2, top + h // 3), (left + w - 2, top + h // 3), 2)
            pygame.draw.line(screen, (139, 69, 19), (left + 2, top + 2 * h // 3), (left + w - 2, top + 2 * h // 3), 2)
        elif self.type == 'турник':
            pygame.draw.line(screen, (100, 100, 100), (self.x - 6, self.y - 8), (self.x - 6, self.y + 4), 2)
            pygame.draw.line(screen, (100, 100, 100), (self.x + 6, self.y - 8), (self.x + 6, self.y + 4), 2)
            pygame.draw.line(screen, (100, 100, 100), (self.x - 6, self.y - 5), (self.x + 6, self.y - 5), 2)
        else:
            pygame.draw.circle(screen, (160, 82, 45), (self.x, self.y), 10, 2)


class FenceBreak:
    def __init__(self, x, y, side, width=40):
        self.x = x
        self.y = y
        self.side = side
        self.width = width
        self.detected = False


def draw_fence(screen, fence_breaks, show_all_fence):
    fence_color = (155, 94, 64)
    thickness = 6

    if show_all_fence:
        def need_break(br):
            return True
    else:
        def need_break(br):
            return br.detected
    x = 0
    while x < 800:
        broken = False
        for br in fence_breaks:
            if br.side == 'top' and need_break(br):
                if br.x - br.width // 2 <= x <= br.x + br.width // 2:
                    broken = True
                    x = br.x + br.width // 2
                    break
        if not broken:
            end_x = min(x + 10, 800)
            pygame.draw.line(screen, fence_color, (x, 0), (end_x, 0), thickness)
            x = end_x
        else:
            x += 1
    x = 0
    while x < 800:
        broken = False
        for br in fence_breaks:
            if br.side == 'bottom' and need_break(br):
                if br.x - br.width // 2 <= x <= br.x + br.width // 2:
                    broken = True
                    x = br.x + br.width // 2
                    break
        if not broken:
            end_x = min(x + 10, 800)
            pygame.draw.line(screen, fence_color, (x, 600 - thickness / 2), (end_x, 600 - thickness / 2), thickness)
            x = end_x
        else:
            x += 1
    y = 0
    while y < 600:
        broken = False
        for br in fence_breaks:
            if br.side == 'left' and need_break(br):
                if br.x - br.width // 2 <= y <= br.x + br.width // 2:
                    broken = True
                    y = br.x + br.width // 2
                    break
        if not broken:
            end_y = min(y + 10, 600)
            pygame.draw.line(screen, fence_color, (0, y), (0, end_y), thickness)
            y = end_y
        else:
            y += 1
    y = 0
    while y < 600:
        broken = False
        for br in fence_breaks:
            if br.side == 'right' and need_break(br):
                if br.x - br.width // 2 <= y <= br.x + br.width // 2:
                    broken = True
                    y = br.x + br.width // 2
                    break
        if not broken:
            end_y = min(y + 10, 600)
            pygame.draw.line(screen, fence_color, (800 - thickness / 2, y), (800 - thickness / 2, end_y), thickness)
            y = end_y
        else:
            y += 1


class Tree:
    def __init__(self, x, y, tree_type):
        self.x = x
        self.y = y
        self.counted = False
        self.type = tree_type

    def draw(self, screen, robot, show_all_trees):
        if show_all_trees or self.counted:
            pass
        else:
            in_lidar = robot.person_in_lidar(self.x, self.y, radius=LIDAR_RADII['tree'])
            in_cam = robot.object_in_cam(self.x, self.y)
            if not (in_lidar or in_cam):
                return

        trunk_w = 10
        trunk_h = 30
        x = self.x - trunk_w / 2
        y = self.y - trunk_h
        pygame.draw.rect(screen, (251, 225, 185), (x, y, trunk_w, trunk_h))
        if self.type == 'Ёлка':
            tiers = [{'width': 20, 'height': 20, 'y': 0}, {'width': 15, 'height': 18, 'y': -15}, {'width': 10, 'height': 16, 'y': -30}]
            for tier in tiers:
                points = [(self.x - tier['width'], y + tier['y']), (self.x + tier['width'], y + tier['y']), (self.x, y + tier['y'] - tier['height'])]
                pygame.draw.polygon(screen, (34, 139, 34), points, 0)
        else:
            pygame.draw.circle(screen, (92, 169, 4), (x + trunk_w / 2, y - trunk_h), 45)


class Building:
    def __init__(self, polygon):
        self.polygon = polygon
        self.x = sum(p[0] for p in polygon) / len(polygon)
        self.y = sum(p[1] for p in polygon) / len(polygon)
        self.counted = False

    def contains_point(self, px, py):
        n = len(self.polygon)
        inside = False
        p1x, p1y = self.polygon[0]
        for i in range(n + 1):
            p2x, p2y = self.polygon[i % n]
            if py > min(p1y, p2y):
                if py <= max(p1y, p2y):
                    if px <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (py - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or px <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def distance_to_point(self, px, py):
        if self.contains_point(px, py):
            return 0.0
        min_dist = float('inf')
        n = len(self.polygon)
        for i in range(n):
            x1, y1 = self.polygon[i]
            x2, y2 = self.polygon[(i + 1) % n]
            dist = self._point_to_segment_dist(px, py, x1, y1, x2, y2)
            min_dist = min(min_dist, dist)
        return min_dist

    def _point_to_segment_dist(self, px, py, x1, y1, x2, y2):
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        return math.hypot(px - proj_x, py - proj_y)

    def ray_intersects(self, ox, oy, dx, dy, max_dist):
        min_t = max_dist
        hit = False
        n = len(self.polygon)
        for i in range(n):
            x1, y1 = self.polygon[i]
            x2, y2 = self.polygon[(i + 1) % n]
            denom = (x1 - x2) * dy - (y1 - y2) * dx
            if abs(denom) < 1e-6:
                continue
            t = ((ox - x1) * (y1 - y2) - (oy - y1) * (x1 - x2)) / denom
            u = -((ox - x1) * dy - (oy - y1) * dx) / denom
            if 0 <= t <= max_dist and 0 <= u <= 1:
                if t < min_t:
                    min_t = t
                    hit = True
        return (min_t, 'building') if hit else (max_dist, None)

    def draw(self, screen):
        pygame.draw.polygon(screen, (100, 100, 100), self.polygon)
        pygame.draw.polygon(screen, (60, 60, 60), self.polygon, 2)

def build_lidar_obstacles(people, cyclists, litters, cars, places, trees):
    obstacles = []
    for p in people:
        obstacles.append((p.x, p.y, LIDAR_RADII['person'], 'person'))
    for c in cyclists:
        obstacles.append((c.x, c.y, LIDAR_RADII['cyclist'], 'cyclist'))
    for l in litters:
        obstacles.append((l.x, l.y, LIDAR_RADII['litter'], 'litter'))
    for car in cars:
        obstacles.append((car.x, car.y, LIDAR_RADII['car'], 'car'))
    for pl in places:
        obstacles.append((pl.x, pl.y, LIDAR_RADII['place'], 'place'))
    for t in trees:
        obstacles.append((t.x, t.y, LIDAR_RADII['tree'], 'tree'))
    return obstacles


def log_event(message, filename=None):
    name = filename or LOG_FILENAME
    with open(name, "a", encoding="utf-8") as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] {message}\n")


def reset_log(filename=None):
    name = filename or LOG_FILENAME
    with open(name, "w", encoding="utf-8") as f:
        f.write("")
