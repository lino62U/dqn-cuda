from controller import Supervisor, Motor, DistanceSensor
import math, random
import torch
import torch.nn as nn
import torch.optim as optim
import collections
import os
import csv

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

# Motores
left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
left_motor.setPosition(float("inf"))
right_motor.setPosition(float("inf"))

# Sensores
sensor_names = ["ps0","ps1","ps2","ps3","ps4","ps5","ps6","ps7"]
sensors = []
for n in sensor_names:
    s = robot.getDevice(n)
    s.enable(timestep)
    sensors.append(s)

goal = robot.getFromDef("goal")
robot_node = robot.getSelf()
goal_field = goal.getField("translation")
robot_translation = robot_node.getField("translation")
robot_rotation = robot_node.getField("rotation")
goal_pos = goal_field.getSFVec3f()
print(f"Posición del Goal: [{goal_pos[0]:.2f}, {goal_pos[1]:.2f}, {goal_pos[2]:.2f}]")

MAX_SPEED = 6.28

# Braitenberg
weights = [
    [-1.5, -1.2], [-1.5, -1.2],
    [-0.7, 0.7], [0.0, 0.0],
    [0.0, 0.0], [0.1, -0.7],
    [-1.0, 0.0], [-1.0, 0.0]
]
offsets = [0.5 * MAX_SPEED, 0.5 * MAX_SPEED]

# DQN
STATE_SIZE = 10
ACTION_SIZE = 6
HIDDEN_SIZE = 128
BUFFER_SIZE = 20000
BATCH_SIZE = 64
LR = 0.5e-3
GAMMA = 0.99
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.999
TARGET_UPDATE = 200
MODEL_PATH = "dqn_robot.pth"
METRICS_CSV = "dqn_metrics.csv"
SUMMARY_TXT = "dqn_summary.txt"
GOAL_THRESHOLD = 0.07
EARLY_OBS_THRESHOLD = 220
TURN_SPEED = 3.5

# ---------------------------------
# Redes
# ---------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, s, a, r, ns, done):
        self.buffer.append((s, a, r, ns, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

q_network = QNetwork(STATE_SIZE, ACTION_SIZE, HIDDEN_SIZE)
target_network = QNetwork(STATE_SIZE, ACTION_SIZE, HIDDEN_SIZE)
target_network.load_state_dict(q_network.state_dict())
optimizer = optim.Adam(q_network.parameters(), lr=LR)
replay_buffer = ReplayBuffer(BUFFER_SIZE)

# ---------------------------------
# Métricas
# ---------------------------------
step_count = 0
episode_count = 0
episode_reward = 0.0
episode_steps = 0
success_count = 0
total_loss = 0.0
loss_count = 0
last_dist = 9999.0
last_angle_diff = math.pi
stuck_steps = 0
STUCK_THRESHOLD = 3
STUCK_SENSOR_THRESH = 250
NO_PROGRESS_THRESHOLD = 5  # Nuevo: steps sin cambio pos/dist

# Historial para estabilidad (últimos 3 front_left/right)
turn_history = collections.deque(maxlen=3)  # Tuplas (front_left, front_right)

# Historial posiciones para stuck
pos_history = collections.deque(maxlen=NO_PROGRESS_THRESHOLD)

# ---------------------------------
# Funciones
# ---------------------------------
def save_initial_position():
    global initial_position, initial_rotation
    initial_position = robot_translation.getSFVec3f()
    initial_rotation = robot_rotation.getSFRotation()
    print("Posición inicial guardada.")

def reset_robot_position():
    global last_dist, last_angle_diff, stuck_steps, turn_history, pos_history
    global episode_reward, episode_steps
    global EPSILON
    # Detener motores antes del reset
    left_motor.setVelocity(0)
    right_motor.setVelocity(0)
    robot.step(timestep)
    # Reset de posición física
    robot_translation.setSFVec3f(initial_position)
    robot_rotation.setSFRotation(initial_rotation)
    # Dos timesteps para que Webots estabilice la física
    for _ in range(3):
        robot.step(timestep)
    # Reset de sensores internos
    last_dist = 9999.0
    last_angle_diff = math.pi
    stuck_steps = 0
    turn_history.clear()
    pos_history.clear()
    # Reset de episodio
    episode_reward = 0.0
    episode_steps = 0
    # Ligero decay de epsilon solo por episodio
    EPSILON = max(EPSILON * EPSILON_DECAY, EPSILON_MIN)

def detect_stuck(raw_vals):
    front_blocked = max(raw_vals[2:6]) > STUCK_SENSOR_THRESH
    left_blocked = max(raw_vals[6:8]) > STUCK_SENSOR_THRESH
    right_blocked = max(raw_vals[0:2]) > STUCK_SENSOR_THRESH
    if front_blocked and (left_blocked or right_blocked):
        left_avg = sum(raw_vals[6:8]) / 2
        right_avg = sum(raw_vals[0:2]) / 2
        return 1 if left_avg < right_avg else -1
    return 0

def detect_no_progress(current_pos, current_dist):
    pos_history.append((current_pos[0], current_pos[1], current_dist))
    if len(pos_history) == NO_PROGRESS_THRESHOLD:
        # Chequea si pos/dist casi igual
        prev_pos, prev_dist = pos_history[0][:2], pos_history[0][2]
        pos_change = abs(current_pos[0] - prev_pos[0]) + abs(current_pos[1] - prev_pos[1])
        dist_change = abs(current_dist - prev_dist)
        if pos_change < 0.01 and dist_change < 0.005:  # Umbrales para "stuck"
            return True
    return False

def braitenberg_speeds(sensor_values):
    left = offsets[0]
    right = offsets[1]
    for i in range(8):
        scaled = sensor_values[i] / 4096.0
        left += scaled * weights[i][0] * MAX_SPEED
        right += scaled * weights[i][1] * MAX_SPEED
    return max(-MAX_SPEED, min(MAX_SPEED, left)), max(-MAX_SPEED, min(MAX_SPEED, right))

def get_state():
    raw_vals = [s.getValue() for s in sensors]
    vals = [v / 4096.0 for v in raw_vals]
    robot_pos = robot_translation.getSFVec3f()
    goal_pos = goal_field.getSFVec3f()
    dx = goal_pos[0] - robot_pos[0]
    dy = goal_pos[1] - robot_pos[1]
    dist = math.sqrt(dx**2 + dy**2)
    dist_norm = 1.0 / (1.0 + dist)
    angle_to_goal = math.atan2(dy, dx)
    robot_angle = robot_rotation.getSFRotation()[3]
    rel_angle = (angle_to_goal - robot_angle + math.pi) % (2*math.pi) - math.pi
    rel_angle_norm = rel_angle / math.pi
    state = torch.tensor(vals + [rel_angle_norm, dist_norm], dtype=torch.float32)
    return state, raw_vals, dist, rel_angle, robot_pos

def is_goal_in_front(dist, rel_angle):
    return dist < 0.20 and abs(rel_angle) < 0.35

def choose_action(state):
    global EPSILON
    if random.random() < EPSILON:
        return random.randint(0, ACTION_SIZE - 1)
    with torch.no_grad():
        return q_network(state.unsqueeze(0)).argmax().item()

def escape_corner():
    print("🚨 Escape de esquina activado (anti-oscilación)")
    left_motor.setVelocity(-4.0)  # Retroceso más fuerte
    right_motor.setVelocity(-4.0)
    for _ in range(15):  # Más tiempo para salir
        robot.step(timestep)
    turn_dir = random.choice([-1, 1])
    left_motor.setVelocity(5.0 * turn_dir)
    right_motor.setVelocity(-5.0 * turn_dir)
    for _ in range(30):  # Giro más largo/random
        robot.step(timestep)
    left_motor.setVelocity(0)
    right_motor.setVelocity(0)
    robot.step(timestep)

def execute_action(action, raw_vals, dist, rel_angle, robot_pos):
    global stuck_steps, turn_history
    # Nuevo: Chequea no progreso (pos/dist estancada)
    if detect_no_progress(robot_pos, dist):
        print(f"😵 No progreso detectado! Pos cambio mínimo, dist={dist:.3f} → Escape!")
        escape_corner()
        stuck_steps = 0
        return

    # Escape si stuck por sensores
    if stuck_steps >= STUCK_THRESHOLD:
        escape_corner()
        stuck_steps = 0
        return

    front_left = max(raw_vals[6:8])
    front_right = max(raw_vals[0:2])
    front_center = max(raw_vals[2:6])
    turn_history.append((front_left, front_right))

    # Evitación temprana si no es el goal
    if not is_goal_in_front(dist, rel_angle):
        if front_center > EARLY_OBS_THRESHOLD or front_left > EARLY_OBS_THRESHOLD or front_right > EARLY_OBS_THRESHOLD:
            # Estabilidad: Promedia últimos 3 para evitar flips
            if len(turn_history) >= 3:
                avg_left = sum(h[0] for h in turn_history) / 3
                avg_right = sum(h[1] for h in turn_history) / 3
                turn_dir = -1 if avg_left < avg_right else 1  # -1: gira izq, 1: der
            else:
                turn_dir = -1 if front_left < front_right else 1
            left_v = -TURN_SPEED * turn_dir
            right_v = TURN_SPEED * turn_dir
            left_motor.setVelocity(left_v)
            right_motor.setVelocity(right_v)
            # Debug oscilación
            if front_center > 200:
                print(f"🛑 Evasión (dir={turn_dir}): C={front_center:.1f}, L={front_left:.1f}, R={front_right:.1f}, rel={rel_angle:.2f}")
            return

    # Nuevo: Giro suave hacia goal si espacio libre y ángulo grande
    max_sensor = max(raw_vals)
    if max_sensor < 150 and abs(rel_angle) > 0.5:  # Espacio + desviado
        turn_dir = -1 if rel_angle > 0 else 1
        turn_speed = 2.0  # Suave
        left_motor.setVelocity(-turn_speed * turn_dir)
        right_motor.setVelocity(turn_speed * turn_dir)
        print(f"🎯 Giro hacia goal (dir={turn_dir}): rel_angle={rel_angle:.2f}")
        return

    # Acción DQN normal
    stuck_dir = detect_stuck(raw_vals)
    if action == 5 and stuck_dir != 0:
        if stuck_dir == 1:
            left_motor.setVelocity(0.5)
            right_motor.setVelocity(4.0)
        else:
            left_motor.setVelocity(4.0)
            right_motor.setVelocity(0.5)
        return
    if action == 0:
        left, right = braitenberg_speeds(raw_vals)
        left_motor.setVelocity(left)
        right_motor.setVelocity(right)
    elif action == 1:
        left_motor.setVelocity(4.0)
        right_motor.setVelocity(4.0)
    elif action == 2:
        left_motor.setVelocity(1.0)
        right_motor.setVelocity(3.0)
    elif action == 3:
        left_motor.setVelocity(3.0)
        right_motor.setVelocity(1.0)
    elif action == 4:
        left_motor.setVelocity(-3.0)
        right_motor.setVelocity(3.0)
    elif action == 5:
        left_motor.setVelocity(-2.0)
        right_motor.setVelocity(-2.0)

def compute_reward(raw_vals, dist, rel_angle):
    global stuck_steps, last_dist, last_angle_diff, episode_reward
    stuck_dir = detect_stuck(raw_vals)
    stuck_steps = stuck_steps + 1 if stuck_dir != 0 else 0
    if max(raw_vals) > 350:
        r = -15
    elif max(raw_vals[2:6]) > 200:
        r = -5
    else:
        angle_reward = 0.2 * (1 - abs(rel_angle)/math.pi) if abs(rel_angle) < last_angle_diff else -0.1
        dist_reward = 1.0 if dist < last_dist else -0.5
        r = angle_reward + 0.3 * dist_reward
        last_dist = dist
        last_angle_diff = abs(rel_angle)
    if stuck_steps > STUCK_THRESHOLD:
        r -= 20
        stuck_steps = STUCK_THRESHOLD
    if dist < GOAL_THRESHOLD:
        r = 100
    episode_reward += r
    return r

def train_dqn():
    global total_loss, loss_count
    if len(replay_buffer) < BATCH_SIZE:
        return None
    batch = replay_buffer.sample(BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
    states = torch.stack(states)
    next_states = torch.stack(next_states)
    actions = torch.tensor(actions)
    rewards = torch.tensor(rewards, dtype=torch.float32)
    dones = torch.tensor(dones, dtype=torch.float32)
    q_values = q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    next_q = target_network(next_states).max(1)[0].detach()
    target = rewards + GAMMA * next_q * (1 - dones)
    loss = nn.MSELoss()(q_values, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
    loss_count += 1
    return loss.item()

# ---------------------------------
# Entrenamiento principal
# ---------------------------------
save_initial_position()

if os.path.exists(MODEL_PATH):
    try:
        state_dict = torch.load(MODEL_PATH)
        q_network.load_state_dict(state_dict)
        target_network.load_state_dict(q_network.state_dict())
        print("Modelo cargado.")
    except:
        print("Error al cargar modelo. Entrenando desde cero.")

print("Iniciando DQN Anti-Oscilación...")

try:
    while robot.step(timestep) != -1:
        state, raw_vals, dist, rel_angle, robot_pos = get_state()
        # Debug cada 50 steps o cuando max>200 (oscilación)
        if step_count % 50 == 0 or max(raw_vals) > 200:
            print(f"Debug step {step_count}: Pos robot [{robot_pos[0]:.2f}, {robot_pos[1]:.2f}], dist={dist:.3f}, rel_angle={rel_angle:.2f} rad ({math.degrees(rel_angle):.1f}°)")
        action = choose_action(state)
        execute_action(action, raw_vals, dist, rel_angle, robot_pos)
        robot.step(timestep)
        next_state, _, next_dist, next_rel_angle, _ = get_state()
        reward = compute_reward(raw_vals, dist, rel_angle)
        done = next_dist < GOAL_THRESHOLD
        episode_steps += 1
        replay_buffer.push(state, action, reward, next_state, done)
        loss = None
        if len(replay_buffer) > BATCH_SIZE:
            loss = train_dqn()
        step_count += 1
        if step_count % TARGET_UPDATE == 0:
            target_network.load_state_dict(q_network.state_dict())
        if done:
            success_count += 1
            episode_count += 1
            print(f"Episodio {episode_count} completado en {episode_steps} pasos. Éxitos totales: {success_count}")
            episode_reward = 0.0
            episode_steps = 0
            reset_robot_position()

except KeyboardInterrupt:
    print("Simulación interrumpida.")

finally:
    torch.save(q_network.state_dict(), MODEL_PATH)
    print("Modelo guardado.")