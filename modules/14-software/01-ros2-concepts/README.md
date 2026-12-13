# 14.1 ROS 2 concepts: nodes, topics, services, TF

Every lesson so far has run as one program. A real robot runs dozens at once: a driver for each sensor and motor, state estimation, mapping, planning, control and a user interface. Some run on the robot and some on a laptop; some were written by other people. They have to exchange data at the right rates, keep running when one of them crashes, and agree on where everything is. The **Robot Operating System** (ROS 2) is the standard middleware for that. It is not an operating system, but a set of conventions, libraries and tools.

ROS 2 isn't needed for this lesson, though everything in it applies directly if you have it. The simulation contains a small discrete-event imitation of ROS 2's machinery, in plain Python, run in simulated time with network latency, message loss and the time each callback takes. That lets the timing problems that trouble real robots be shown and measured. Each concept also comes with the real `rclpy` (ROS 2's Python library) code that does the same thing.

> **Learning objectives.** By the end of this lesson you can:
> - describe a robot's software as a graph of nodes connected by topics, services and actions
> - choose quality-of-service settings (history depth, reliability, durability) for sensor data, commands and maps
> - explain how executors run callbacks, and keep slow work from starving a control loop
> - use services correctly, and recognize the synchronous-call deadlock
> - look up transforms in a TF tree at the right time, and explain the map, odom and base_link frames
> - write the corresponding rclpy and tf2 code

---

## 1. Nodes and topics

A **node** is a process (or part of one) that does one job. Nodes talk through **topics**: named, typed streams of messages. A publisher sends without knowing who listens, and a subscriber receives without knowing who sent. The simulation's robot drives a 6 m × 4 m loop with five nodes:

| Topic | Message type (real ROS 2) | Publisher | Subscribers | Rate | Latency |
|---|---|---|---|---|---|
| `/odom` | `nav_msgs/msg/Odometry` | driver | – | 50 Hz | – |
| `/scan` | `sensor_msgs/msg/LaserScan` | lidar | localizer | 10 Hz | 0.64 ms |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | controller | driver | 20 Hz | 0.63 ms |
| `/plan` | `nav_msgs/msg/Path` | planner | – | 1 Hz | – |

The transforms are `map → odom` (from the localizer, 10 Hz), `odom → base_link` (from the driver, 50 Hz) and `base_link → laser` (static). The robot drives 24 m round the loop and tracks it to 2.7 cm RMS.

Nothing in the controller knows whether `/scan` comes from a real lidar, a simulator or a recording, or which computer runs the localizer. That decoupling is the point of the design: any node can be restarted, replaced, moved or recorded (`ros2 bag record`) and played back, and the others don't notice. In `rclpy` the controller is:

```python
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class Controller(Node):
    def __init__(self):
        super().__init__("controller")
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)   # topic, queue depth
        self.timer = self.create_timer(0.05, self.tick)           # 20 Hz

    def tick(self):
        msg = Twist()
        msg.linear.x = 0.6         # m/s, forward (REP 103: SI units, x forward)
        msg.angular.z = 0.2        # rad/s, counter-clockwise
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = Controller()
    rclpy.spin(node)               # run its callbacks until shutdown
    node.destroy_node()
    rclpy.shutdown()
```

and a subscriber is `self.create_subscription(LaserScan, "scan", self.on_scan, qos)`, with `on_scan(self, msg)` called for each message. ROS 2 finds publishers and subscribers automatically (through DDS discovery). Command-line tools look at the running graph: `ros2 node list`, `ros2 topic list -t`, `ros2 topic hz /scan`, `ros2 topic echo /cmd_vel`, and `rqt_graph` to draw it.

## 2. Quality of service

Every publisher and subscription has a **QoS profile**. Three settings matter most.

**History depth** (`KEEP_LAST` *n*) is how many unprocessed messages a subscription keeps; when it is full, the oldest is dropped (exercise 6). Take a 40 Hz lidar feeding a subscriber that needs 60 ms per scan, so it can handle only about 16 per second:

| Depth | Scans processed in 10 s | Dropped from the queue | Age of the scan being processed |
|---|---|---|---|
| 1 | 167 | 232 | 16 ms (26 ms at worst) |
| 10 | 167 | 223 | 241 ms (251 ms) |
| 100 | 167 | 133 | **2.5 s** (2.5 s) |

The subscriber processes the same number of scans whatever the depth. With a deep queue it keeps every scan and falls behind, working on data seconds old. For sensor data, the freshest message is the one that matters, so use a small depth and accept the drops.

**Reliability** decides whether lost messages are resent. Here a 10 Hz topic crosses a Wi-Fi link that loses 10 % of packets:

| Reliability | Delivered | Latency, median | 99th percentile |
|---|---|---|---|
| `BEST_EFFORT` | 92.2 % | 6.3 ms | 10.8 ms |
| `RELIABLE` | 100 % | 6.4 ms | 38.3 ms |

Reliable delivery gets everything through, and the resent messages arrive late. Sensor streams usually use best effort: the next scan is coming anyway, and a late one is worse than none. Commands, maps, parameters and anything sent only once use reliable.

**Durability** decides what a subscriber that joins late receives. A map published once at startup, with a visualizer started 5 s later: with `VOLATILE` the visualizer receives nothing; with `TRANSIENT_LOCAL` the publisher keeps the last message for late joiners, and it receives the map. (ROS 1 called this a latched topic.)

```python
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.qos import qos_profile_sensor_data            # best effort, depth 5

scan_sub = self.create_subscription(LaserScan, "scan", self.on_scan,
                                    qos_profile_sensor_data)
map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
map_pub = self.create_publisher(OccupancyGrid, "map", map_qos)
```

A subscription can't ask for more than the publisher offers. A `RELIABLE` subscription to a `BEST_EFFORT` publisher, or a `TRANSIENT_LOCAL` subscription to a `VOLATILE` one, is incompatible, and no messages flow at all. `ros2 topic info /scan --verbose` shows each side's QoS.

## 3. Executors and callbacks

A node does its work in **callbacks**: timer ticks, incoming messages, service requests. An **executor** (`rclpy.spin` uses a single-threaded one) waits for work and runs the callbacks, one at a time on one thread unless you give it more (exercises 7 and 8). Put the 20 Hz controller (2 ms per tick) in the same process as a planner that thinks for 0.6 s once a second. The robot's base also has a watchdog: with no command for 0.5 s it stops, as ros2_control's `diff_drive_controller` does with its `cmd_vel_timeout`.

| Setup | Control tick late: median | Worst | Watchdog stops | Distance in 40 s |
|---|---|---|---|---|
| separate processes (own executors) | 0 | 0 | 0 | 24.0 m |
| **one single-threaded executor** | 117 ms | **597 ms** | **40** | 20.6 m |
| one multi-threaded executor (2 threads) | 0 | 0 | 0 | 24.0 m |

While the planner's callback runs, twelve control ticks wait their turn. No command reaches the base, its watchdog stops the robot, and it stops once a second, every second. Keep slow work off the control loop's thread: put it in another process, another executor, or more threads. In `rclpy`, callbacks in one **mutually exclusive callback group** never run at the same time, so give the control loop and the planner different groups and spin a multi-threaded executor:

```python
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor

self.create_timer(0.05, self.control, callback_group=MutuallyExclusiveCallbackGroup())
self.create_timer(1.0, self.plan, callback_group=MutuallyExclusiveCallbackGroup())
...
executor = MultiThreadedExecutor(num_threads=2)
executor.add_node(node)
executor.spin()
```

(In Python, threads share the interpreter, so CPU-heavy work in two threads doesn't run truly in parallel. Heavy computation belongs in its own process, or in C++.)

## 4. Services and actions

A **service** is a request and a response: "save the map", "what is the plan from A to B?". The server's callback receives the request and fills in the response. Here a timer callback calls a service that takes 20 ms (2 ms each way):

| Call | Answered | Round trip |
|---|---|---|
| asynchronous (`call_async`, answer in a callback) | 11 of 11 | 25 ms |
| **synchronous, inside a callback, single-threaded executor** | **0 of 1: deadlock** | – |
| synchronous, inside a callback, two threads | 11 of 11 | 24 ms |

The synchronous call waits for its response. But the response is delivered as work for the same executor, whose only thread is the one waiting, so neither can proceed. This is a classic ROS 2 bug. Call services asynchronously from callbacks, or give the response its own thread (a multi-threaded executor and a reentrant callback group):

```python
from example_interfaces.srv import AddTwoInts

# server
self.srv = self.create_service(AddTwoInts, "add_two_ints", self.handle)

def handle(self, request, response):
    response.sum = request.a + request.b
    return response

# client: ask, and carry on; the answer arrives in a callback
self.cli = self.create_client(AddTwoInts, "add_two_ints")
self.cli.wait_for_service(timeout_sec=1.0)
future = self.cli.call_async(AddTwoInts.Request(a=2, b=3))
future.add_done_callback(lambda f: self.get_logger().info(f"sum = {f.result().sum}"))
```

Long tasks, such as driving to a goal, use an **action** instead: a goal, a stream of feedback while it runs, a result at the end, and the option to cancel it. Nav2's `navigate_to_pose` is an action.

## 5. TF: where everything is, and when

A robot has many coordinate frames: the map, the odometry origin, the robot's base, each sensor, each link of an arm. **tf2** keeps them in a tree. Each edge is a transform from a parent frame to a child, published as `geometry_msgs/msg/TransformStamped` on `/tf` (or `/tf_static` for fixed ones). Any node can then ask for the transform between any two frames. tf2 walks the tree up to the closest common ancestor and back down, composing the transforms (exercises 1 and 2). `lookup_transform(target, source, time)` returns the transform that maps coordinates in `source` into `target`.

Every transform and every sensor message carries a **time stamp**: when it was true. tf2 keeps a few seconds of history for each edge and interpolates between stamps (exercises 3 and 4). It refuses to extrapolate: asking for the pose at 3.5 s, when the newest transform is from 3.0 s, raises an error rather than guessing.

Using the right time matters. The robot turns on the spot at 1 rad/s; a lidar point 5 m ahead is placed in the map using the transform at the scan's own stamp, or the latest transform when the scan arrives:

| Scan delay | Latest transform: error at 5 m | Transform at the scan's stamp |
|---|---|---|
| 10 ms | 5.0 cm | 0.00 cm |
| 50 ms | **25.0 cm** | 0.00 cm |
| 100 ms | **50.0 cm** | 0.00 cm |
| 200 ms | 99.8 cm | 0.00 cm |

The error is the angle turned during the delay times the range. Always look up the transform for the message's stamp:

```python
import math
from tf2_ros import Buffer, TransformListener, TransformBroadcaster, TransformException
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from rclpy.duration import Duration

self.tf_buffer = Buffer()
# the listener fills the buffer from /tf and /tf_static
self.tf_listener = TransformListener(self.tf_buffer, self)

def on_scan(self, msg):
    try:
        T = self.tf_buffer.lookup_transform("map", msg.header.frame_id,
                                            Time.from_msg(msg.header.stamp),
                                            timeout=Duration(seconds=0.1))
    except TransformException as e:
        self.get_logger().warn(f"no transform yet: {e}")
        return
    ...

# publishing odom -> base_link
self.br = TransformBroadcaster(self)
t = TransformStamped()
t.header.stamp = self.get_clock().now().to_msg()
t.header.frame_id, t.child_frame_id = "odom", "base_link"
t.transform.translation.x, t.transform.translation.y = x, y
t.transform.rotation.z = math.sin(theta / 2)      # a quaternion for a turn about z
t.transform.rotation.w = math.cos(theta / 2)
self.br.sendTransform(t)
```

The simulation hit two real timing problems while building this. First, a scan often arrives before the odometry for its stamp, so the lookup fails. The localizer has to wait and retry, which is what tf2's `MessageFilter` does for you. Second, a lookup of the *latest* `map → base_link` is held back to the newest time at which every link is known, the time of the last scan. Localizers such as AMCL therefore stamp `map → odom` slightly in the future (their `transform_tolerance` parameter).

## 6. map, odom and base_link

ROS's convention for mobile robots (REP 105) uses three frames:
- **`base_link`** is fixed to the robot.
- **`odom`** is where odometry started: the robot's pose in it is **continuous**, and **drifts**.
- **`map`** is the world: the pose in it is **accurate**, and **jumps** when localization corrects it.

Over the same 40 s drive:

| Pose | Smooth? | Accurate? |
|---|---|---|
| `odom → base_link` (wheel odometry, 3 % scale error) | yes: no steps beyond the motion (0.4 mm) | no: 2.27 m off after 40 s |
| `map → base_link` (with localization) | no: jumps up to 5.2 cm at corrections | yes: 2.1 cm (median) |

So the localizer publishes the correction `map → odom`, not `map → base_link`. That keeps the tree a tree, since `base_link` can have only one parent, and leaves the driver's smooth `odom → base_link` unbroken. Short-term control, such as a velocity loop or a docking motion, works in `odom`, where the robot never jumps. Global goals are given in `map`. `ros2 run tf2_ros tf2_echo map base_link` prints the transform live, and `ros2 run tf2_tools view_frames` draws the tree.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the ROS 2 Lab](tool.html) (works on the course website). **Topics**: a publisher feeding a slow subscriber over a lossy link; set the rates, history depth, reliability and loss, and watch the queue, the drops and the age of the data. **Executor**: timers and their callbacks on one or two threads, drawn on a timeline; make one callback slow and watch the others wait. **TF**: the map, odom, base_link and laser tree on a robot that drives and turns; place lidar points with the transform at the scan's stamp or the latest one, and watch odom drift while map jumps.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| A deep queue on a sensor topic | The node acts on data seconds old | Depth 1–5 for sensor data; drop, don't queue |
| A reliable subscription to a best-effort publisher | No messages at all, no error | Match QoS; check with `ros2 topic info --verbose` |
| A late subscriber to a one-shot topic (map, robot description) | It never receives the message | `TRANSIENT_LOCAL` durability on both sides |
| Slow work in the same single-threaded executor as control | Late control ticks, watchdog stops, jerky motion | Another process, or a multi-threaded executor with separate callback groups |
| A synchronous service call inside a callback | The node hangs | `call_async` with a done callback |
| Looking up the latest transform for a sensor message | Points smeared or misplaced while the robot moves | Look up at `msg.header.stamp`; wait for the transform (`MessageFilter`) |
| Stamping messages with the time of publishing, not of measuring | The same smearing, hidden | Stamp when the data was captured |
| Publishing `map → base_link` from the localizer | Two parents for `base_link`, or jumps in the odometry | Publish `map → odom` (REP 105) |
| Mixing units or axis conventions | Robots that drive backwards or turn the wrong way | REP 103: SI units, x forward, y left, z up, counter-clockwise positive |

---

## Check your understanding

<details>
<summary>1. A 40 Hz camera feeds a detector that runs at 10 Hz. With depth 100, what is the age of the images it processes after a minute? With depth 1?</summary>

With depth 100 the queue fills in about 3 s (it gains 30 images a second) and stays full. Each image then waits for the 99 ahead of it, at 0.1 s each, so the detector works on images about 10 s old. With depth 1 it always takes the newest, at most one frame old: 25 ms plus its own 100 ms. Both settings process 10 images a second; only depth 1 gives fresh results.

</details>

<details>
<summary>2. Which reliability and durability would you choose for /cmd_vel, /scan, /map and /robot_description?</summary>

`/scan`: best effort, volatile, small depth (stale or lost scans don't matter; the next one is coming). `/cmd_vel`: reliable, volatile, small depth (a lost command can matter; an old one is useless, and a watchdog covers the gaps). `/map` and `/robot_description`: reliable and transient local, depth 1 (published rarely, and every node that starts later needs the last one).

</details>

<details>
<summary>3. A timer callback calls client.call(request) (the synchronous version) and the node freezes. Why, and what are the two fixes?</summary>

`call()` blocks the thread until the response's future is completed. The future is completed by the executor when the response arrives, and the executor's only thread is the one that is blocked. The fixes: use `call_async()` and handle the result in a done callback (or a later timer tick), or put the client in a reentrant callback group and spin a multi-threaded executor so another thread can deliver the response.

</details>

<details>
<summary>4. A robot turns at 0.5 rad/s and its lidar data arrives 80 ms late. How far off is a wall 10 m away if you use the latest transform?</summary>

The robot has turned $0.5 \times 0.08 = 0.04$ rad since the scan, so a point 10 m away is misplaced by about $10 \times 0.04 = 0.4$ m. That is enough to put a wall inside a corridor. With the transform at the scan's stamp the error disappears (up to the accuracy of the transforms themselves).

</details>

<details>
<summary>5. Why does a localizer publish map → odom rather than map → base_link?</summary>

`base_link` already has a parent: `odom`, through the odometry. A frame can have only one parent in a tree, and the odometry's `odom → base_link` must stay smooth for controllers that rely on it. So the localizer computes what `map → odom` must be for `map → odom → base_link` to equal its estimate of the robot's pose, and publishes that. When the localizer corrects itself, only the `map → odom` link jumps.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/14-software/01-ros2-concepts/sim/ros_sim.py
```

It prints all six acts (in about a second) and then animates:

- the robot's true path round the loop, its drifting odometry and its localized pose
- its speed when the planner shares the controller's thread: the watchdog stops it every second
- how late each control tick starts, in the two setups

Try:

```bash
# just the numbers
python modules/14-software/01-ros2-concepts/sim/ros_sim.py --headless

# other network and sensor noise
python modules/14-software/01-ros2-concepts/sim/ros_sim.py --seed 2

# save the animation
python modules/14-software/01-ros2-concepts/sim/ros_sim.py --save ros.gif
```

If you have ROS 2 installed, the `Controller` node in section 1 is complete and runs with `python3` once ROS 2 is sourced. The other snippets are parts of nodes: their lines go in a `Node` subclass's `__init__` and methods. (They weren't run here; this lesson's simulation needs no ROS 2.) Lesson 14.2 builds the course's algorithms into complete ROS 2 nodes.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/14-software/01-ros2-concepts
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `frame_path` | The path between two frames in a tree |
| 2 | `lookup_transform` | Composing transforms along it |
| 3 | `interpolate_se2` | Between two stamped poses |
| 4 | `buffer_lookup` | A transform buffer that refuses to extrapolate |
| 5 | `transform_points` | Moving points between frames |
| 6 | `keep_last_push` | A `KEEP_LAST` history queue |
| 7 | `executor_timeline` | A single-threaded executor |
| 8 | `lateness` | How late each callback starts |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- The ROS 2 documentation, docs.ros.org: the tutorials on writing publishers and subscribers, services, and tf2 in Python; "About Quality of Service settings"; "Executors"; and "Synchronous vs. asynchronous service clients".
- S. Macenski, T. Foote, B. Gerkey, C. Lalancette and W. Woodall, "Robot Operating System 2: design, architecture, and uses in the wild", *Science Robotics*, 7(66), 2022.
- T. Foote, "tf: the transform library", *IEEE TePRA*, 2013.
- REP 103, "Standard units of measure and coordinate conventions", and REP 105, "Coordinate frames for mobile platforms", ros.org/reps.
- S. Macenski, F. Martín, R. White and J. Ginés Clavero, "The Marathon 2: a navigation system", *IROS*, 2020 (Nav2).

**Previous:** [13.3 Imitation learning](../../13-advanced-control/03-imitation-learning/) · **Next:** [14.2 Moving the course's algorithms into ROS 2 nodes](../02-ros2-nodes/)
