"""A stand-in for the parts of ROS 2 that the robocourse nodes use, so they run here, unchanged, without ROS.

install(world) puts modules named rclpy, rclpy.node, rclpy.time, rclpy.duration, rclpy.qos, tf2_ros, std_msgs.msg,
builtin_interfaces.msg, geometry_msgs.msg, nav_msgs.msg and sensor_msgs.msg into sys.modules. They provide the same
names, fields and behaviour the nodes rely on (publishers, subscriptions with QoS depth and durability, timers,
parameters, logging, a simulated clock, and a tf2 buffer with stamped lookups), driven by a World of simulated time.
It is a teaching double, not ROS: it covers only what the nodes call, runs everything in one process, and delivers
every message after a fixed small latency. Messages are deep-copied on delivery, as serialization would.
"""

from __future__ import annotations

import copy
import heapq
import math
import sys
import types


# ==========================================================================
# Simulated time and the message bus

class World:
    def __init__(self, latency=0.0005):
        self.t, self.q, self.seq, self.latency = 0.0, [], 0, latency
        self.topics = {}                   # name -> list of subscriptions
        self.latched = {}                  # name -> last message from a transient-local publisher
        self.publishers = {}               # name -> list of (node name, type name)
        self.counts = {}                   # name -> messages published
        self.nodes, self.logs = [], []
        self.clock_offset = {}             # node name -> seconds its clock is off (to break things on purpose)
        self.params = {}                   # node name -> {parameter: value} (what a launch file would pass)
        self.echo_logs = False

    def at(self, t, fn):
        heapq.heappush(self.q, (t, self.seq, fn))
        self.seq += 1

    def run(self, until):
        while self.q and self.q[0][0] <= until:
            t, _, fn = heapq.heappop(self.q)
            self.t = t
            fn()
        self.t = until

    def publish(self, topic, msg, transient_local):
        self.counts[topic] = self.counts.get(topic, 0) + 1
        if transient_local:
            self.latched[topic] = copy.deepcopy(msg)
        for sub in list(self.topics.get(topic, [])):
            m = copy.deepcopy(msg)
            self.at(self.t + self.latency, lambda s=sub, m=m: s._deliver(m))


WORLD: World | None = None


# ==========================================================================
# Messages: plain classes with the same field names and defaults as the ROS 2 definitions

def _msg(name, fields):
    def __init__(self, **kw):
        for f, default in fields.items():
            setattr(self, f, kw.pop(f) if f in kw else (default() if callable(default) else default))
        if kw:
            raise TypeError(f"{name} has no field(s) {sorted(kw)}")

    def __repr__(self):
        return f"{name}(" + ", ".join(f"{f}={getattr(self, f)!r}" for f in fields) + ")"
    return type(name, (), {"__init__": __init__, "__repr__": __repr__, "_fields": tuple(fields)})


TimeMsg = _msg("Time", {"sec": 0, "nanosec": 0})
Header = _msg("Header", {"stamp": TimeMsg, "frame_id": ""})
Vector3 = _msg("Vector3", {"x": 0.0, "y": 0.0, "z": 0.0})
Point = _msg("Point", {"x": 0.0, "y": 0.0, "z": 0.0})
Quaternion = _msg("Quaternion", {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0})
Pose = _msg("Pose", {"position": Point, "orientation": Quaternion})
PoseStamped = _msg("PoseStamped", {"header": Header, "pose": Pose})
PoseWithCovariance = _msg("PoseWithCovariance", {"pose": Pose, "covariance": lambda: [0.0] * 36})
Twist = _msg("Twist", {"linear": Vector3, "angular": Vector3})
TwistWithCovariance = _msg("TwistWithCovariance", {"twist": Twist, "covariance": lambda: [0.0] * 36})
Transform = _msg("Transform", {"translation": Vector3, "rotation": Quaternion})
TransformStamped = _msg("TransformStamped", {"header": Header, "child_frame_id": "", "transform": Transform})
Odometry = _msg("Odometry", {"header": Header, "child_frame_id": "", "pose": PoseWithCovariance, "twist": TwistWithCovariance})
MapMetaData = _msg("MapMetaData", {"map_load_time": TimeMsg, "resolution": 0.0, "width": 0, "height": 0, "origin": Pose})
OccupancyGrid = _msg("OccupancyGrid", {"header": Header, "info": MapMetaData, "data": list})
Path = _msg("Path", {"header": Header, "poses": list})
JointState = _msg("JointState", {"header": Header, "name": list, "position": list, "velocity": list, "effort": list})
LaserScan = _msg("LaserScan", {"header": Header, "angle_min": 0.0, "angle_max": 0.0, "angle_increment": 0.0,
                               "time_increment": 0.0, "scan_time": 0.0, "range_min": 0.0, "range_max": 0.0,
                               "ranges": list, "intensities": list})
TFMessage = _msg("TFMessage", {"transforms": list})


# ==========================================================================
# rclpy

class Time:
    """rclpy.time.Time: Time() is time zero, which lookup_transform reads as 'the latest available'."""

    def __init__(self, *, seconds=0, nanoseconds=0):
        self.nanoseconds = int(round(seconds * 1e9)) + int(nanoseconds)

    def to_msg(self):
        return TimeMsg(sec=self.nanoseconds // 1_000_000_000, nanosec=self.nanoseconds % 1_000_000_000)

    @classmethod
    def from_msg(cls, msg):
        return cls(nanoseconds=msg.sec * 1_000_000_000 + msg.nanosec)


class Duration:
    def __init__(self, *, seconds=0, nanoseconds=0):
        self.nanoseconds = int(round(seconds * 1e9)) + int(nanoseconds)


class ReliabilityPolicy:
    RELIABLE, BEST_EFFORT = "reliable", "best_effort"


class DurabilityPolicy:
    VOLATILE, TRANSIENT_LOCAL = "volatile", "transient_local"


class HistoryPolicy:
    KEEP_LAST, KEEP_ALL = "keep_last", "keep_all"


class QoSProfile:
    def __init__(self, depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                 history=HistoryPolicy.KEEP_LAST):
        self.depth, self.reliability, self.durability, self.history = depth, reliability, durability, history


qos_profile_sensor_data = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)


def _qos(q):
    return q if isinstance(q, QoSProfile) else QoSProfile(depth=int(q))


class _Clock:
    def __init__(self, node):
        self.node = node

    def now(self):
        return Time(seconds=WORLD.t + WORLD.clock_offset.get(self.node.get_name(), 0.0))


class _Logger:
    def __init__(self, name):
        self.name, self.last = name, {}

    def _log(self, level, msg, throttle_duration_sec=None, **_):
        if throttle_duration_sec:
            key = (level, msg.split(":")[0])
            if WORLD.t - self.last.get(key, -1e9) < throttle_duration_sec:
                return
            self.last[key] = WORLD.t
        WORLD.logs.append((WORLD.t, level, self.name, msg))
        if WORLD.echo_logs:
            print(f"   [{level}] [{WORLD.t:7.3f}] [{self.name}]: {msg}")

    def info(self, msg, **kw):
        self._log("INFO", msg, **kw)

    def warning(self, msg, **kw):
        self._log("WARN", msg, **kw)

    warn = warning

    def error(self, msg, **kw):
        self._log("ERROR", msg, **kw)

    def debug(self, msg, **kw):
        pass


class _Param:
    def __init__(self, name, value):
        self.name, self.value = name, value


class _Publisher:
    def __init__(self, node, msg_type, topic, qos):
        self.node, self.topic, self.qos = node, _resolve(topic), _qos(qos)
        WORLD.publishers.setdefault(self.topic, []).append((node.get_name(), msg_type.__name__))

    def publish(self, msg):
        WORLD.publish(self.topic, msg, self.qos.durability == DurabilityPolicy.TRANSIENT_LOCAL)


class _Subscription:
    def __init__(self, node, msg_type, topic, cb, qos):
        self.node, self.topic, self.cb, self.qos = node, _resolve(topic), cb, _qos(qos)
        self.type_name = msg_type.__name__
        WORLD.topics.setdefault(self.topic, []).append(self)
        if self.qos.durability == DurabilityPolicy.TRANSIENT_LOCAL and self.topic in WORLD.latched:
            m = copy.deepcopy(WORLD.latched[self.topic])
            WORLD.at(WORLD.t + WORLD.latency, lambda: self._deliver(m))

    def _deliver(self, msg):
        if self.node._alive:
            self.cb(msg)


def _resolve(topic):
    return topic if topic.startswith("/") else "/" + topic


class Node:
    def __init__(self, node_name, **_):
        self._name = node_name
        self._params = {}
        self._overrides = dict(WORLD.params.get(node_name, {}))
        self._alive = True
        self._clock = _Clock(self)
        self._logger = _Logger(node_name)
        self.subscriptions, self.publishers = [], []
        WORLD.nodes.append(self)

    def get_name(self):
        return self._name

    def get_clock(self):
        return self._clock

    def get_logger(self):
        return self._logger

    def declare_parameter(self, name, value=None, *_, **__):
        v = self._overrides.get(name, value)
        self._params[name] = _Param(name, v)
        return self._params[name]

    def get_parameter(self, name):
        return self._params[name]

    def create_publisher(self, msg_type, topic, qos):
        p = _Publisher(self, msg_type, topic, qos)
        self.publishers.append(p)
        return p

    def create_subscription(self, msg_type, topic, callback, qos, **_):
        s = _Subscription(self, msg_type, topic, callback, qos)
        self.subscriptions.append(s)
        return s

    def create_timer(self, period, callback, **_):
        def tick():
            if self._alive:
                callback()
                WORLD.at(WORLD.t + period, tick)
        WORLD.at(WORLD.t + period, tick)

    def destroy_node(self):
        self._alive = False


# ==========================================================================
# tf2_ros

class TransformException(Exception):
    pass


class LookupException(TransformException):
    pass


class ConnectivityException(TransformException):
    pass


class ExtrapolationException(TransformException):
    pass


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Buffer:
    """A tf2 buffer for planar transforms: per child frame, its parent and a history of stamped (x, y, yaw)."""

    def __init__(self, cache_time=None, node=None):
        self.parent, self.hist = {}, {}

    def _set(self, t, static):
        child, parent = t.child_frame_id, t.header.frame_id
        self.parent[child] = parent
        st = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        pose = (t.transform.translation.x, t.transform.translation.y, _yaw(t.transform.rotation))
        if static:
            self.hist[child] = ([-1e18, 1e18], [pose, pose])
            return
        stamps, poses = self.hist.setdefault(child, ([], []))
        if stamps and st <= stamps[-1]:
            return
        stamps.append(st)
        poses.append(pose)
        while len(stamps) > 2 and stamps[0] < st - 10.0:
            stamps.pop(0)
            poses.pop(0)

    def _chain(self, f):
        out = [f]
        while out[-1] in self.parent:
            out.append(self.parent[out[-1]])
        return out

    def _at(self, child, t):
        st, ps = self.hist[child]
        if t < st[0] - 1e-9 or t > st[-1] + 1e-9:
            raise ExtrapolationException(f"Lookup would require extrapolation: {child} is known for "
                                         f"[{st[0]:.3f}, {st[-1]:.3f}], asked for {t:.3f}")
        k = max(0, min(len(st) - 2, next((i for i in range(len(st) - 1) if st[i + 1] >= t), len(st) - 2)))
        s = 0.0 if st[k + 1] == st[k] else (t - st[k]) / (st[k + 1] - st[k])
        p0, p1 = ps[k], ps[k + 1]
        d = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
        return p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]), p0[2] + s * d

    def lookup_transform(self, target_frame, source_frame, time, timeout=None):
        for f in (target_frame, source_frame):
            if f not in self.parent and f not in self.parent.values():
                raise LookupException(f'"{f}" passed to lookupTransform argument does not exist.')
        cs, ct = self._chain(source_frame), self._chain(target_frame)
        common = next((f for f in cs if f in ct), None)
        if common is None:
            raise ConnectivityException(f"Could not find a connection between '{target_frame}' and '{source_frame}'")
        up_s, up_t = cs[:cs.index(common)], ct[:ct.index(common)]
        t = time.nanoseconds * 1e-9
        if time.nanoseconds == 0:                                   # Time(): the latest time all links share
            t = min([self.hist[f][0][-1] for f in up_s + up_t] or [0.0])

        def compose(path):
            x, y, th = 0.0, 0.0, 0.0
            for child in reversed(path):                            # from the common ancestor down
                cx, cy, cth = self._at(child, t)
                x, y, th = x + math.cos(th) * cx - math.sin(th) * cy, y + math.sin(th) * cx + math.cos(th) * cy, th + cth
            return x, y, th
        xs, ys, ths = compose(up_s)
        xt, yt, tht = compose(up_t)
        c, s = math.cos(tht), math.sin(tht)
        x, y = c * (xs - xt) + s * (ys - yt), -s * (xs - xt) + c * (ys - yt)
        th = ths - tht
        out = TransformStamped()
        out.header.stamp = Time(seconds=t).to_msg()
        out.header.frame_id, out.child_frame_id = target_frame, source_frame
        out.transform.translation.x, out.transform.translation.y = x, y
        out.transform.rotation.z, out.transform.rotation.w = math.sin(th / 2), math.cos(th / 2)
        return out


class TransformListener:
    def __init__(self, buffer, node, **_):
        self.buffer = buffer
        node.create_subscription(TFMessage, "/tf", lambda m: [buffer._set(t, False) for t in m.transforms], 100)
        node.create_subscription(TFMessage, "/tf_static", lambda m: [buffer._set(t, True) for t in m.transforms],
                                 QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL))


class TransformBroadcaster:
    def __init__(self, node, **_):
        self.pub = node.create_publisher(TFMessage, "/tf", 100)

    def sendTransform(self, transform):
        ts = transform if isinstance(transform, list) else [transform]
        self.pub.publish(TFMessage(transforms=ts))


class StaticTransformBroadcaster:
    def __init__(self, node, **_):
        self.pub = node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.all = {}

    def sendTransform(self, transform):
        for t in (transform if isinstance(transform, list) else [transform]):
            self.all[t.child_frame_id] = t
        self.pub.publish(TFMessage(transforms=list(self.all.values())))


# ==========================================================================

def install(world):
    """Make `import rclpy`, `from nav_msgs.msg import Path`, `from tf2_ros import Buffer`, ... resolve to this file."""
    global WORLD
    WORLD = world

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m
    rclpy = mod("rclpy", init=lambda args=None: None, shutdown=lambda: None, spin=lambda node: None, ok=lambda: True)
    rclpy.node = mod("rclpy.node", Node=Node)
    rclpy.time = mod("rclpy.time", Time=Time)
    rclpy.duration = mod("rclpy.duration", Duration=Duration)
    rclpy.qos = mod("rclpy.qos", QoSProfile=QoSProfile, ReliabilityPolicy=ReliabilityPolicy,
                    DurabilityPolicy=DurabilityPolicy, HistoryPolicy=HistoryPolicy,
                    qos_profile_sensor_data=qos_profile_sensor_data)
    mod("builtin_interfaces"); mod("builtin_interfaces.msg", Time=TimeMsg)
    mod("std_msgs"); mod("std_msgs.msg", Header=Header)
    mod("geometry_msgs"); mod("geometry_msgs.msg", Vector3=Vector3, Point=Point, Quaternion=Quaternion, Pose=Pose,
                              PoseStamped=PoseStamped, Twist=Twist, Transform=Transform,
                              TransformStamped=TransformStamped, PoseWithCovariance=PoseWithCovariance,
                              TwistWithCovariance=TwistWithCovariance)
    mod("nav_msgs"); mod("nav_msgs.msg", Odometry=Odometry, OccupancyGrid=OccupancyGrid, MapMetaData=MapMetaData, Path=Path)
    mod("sensor_msgs"); mod("sensor_msgs.msg", JointState=JointState, LaserScan=LaserScan)
    mod("tf2_msgs"); mod("tf2_msgs.msg", TFMessage=TFMessage)
    mod("tf2_ros", Buffer=Buffer, TransformListener=TransformListener, TransformBroadcaster=TransformBroadcaster,
        StaticTransformBroadcaster=StaticTransformBroadcaster, TransformException=TransformException,
        LookupException=LookupException, ConnectivityException=ConnectivityException,
        ExtrapolationException=ExtrapolationException)
