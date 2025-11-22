import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import time 
import math
import os
import csv # 🆕 Importación para manejar archivos CSV

# Importaciones de Webots
from controller import Supervisor, DistanceSensor, Motor, GPS, Compass

# --- 1. CONFIGURACIÓN DEL ENTORNO WEBOTS Y RL ---

# Constantes del Robot y Entorno
TIME_STEP = 64
MAX_SPEED = 6.28 # Velocidad máxima del e-puck
NUM_SENSORS = 8
COLLISION_THRESHOLD = 800.0 # Umbral de sensor para considerar peligro (ajustar)
GOAL_DISTANCE_THRESHOLD = 0.1 # Distancia para considerar éxito (10 cm)

# 🗺️ LÍMITES DEL MUNDO AJUSTADOS PARA ARENA DE 0.5m x 0.5m CENTRADA
# [X_min, X_max, Z_min, Z_max]
WORLD_LIMITS = [-0.25, 0.25, -0.25, 0.25]

# Acciones Discretas
ACTIONS = [
    (MAX_SPEED, MAX_SPEED),      # 0: Adelante (Forward)
    (-MAX_SPEED, MAX_SPEED),     # 1: Girar Izquierda (Turn Left in place)
    (MAX_SPEED, -MAX_SPEED),     # 2: Girar Derecha (Turn Right in place)
    (-MAX_SPEED * 0.5, -MAX_SPEED * 0.5), # 3: Atrás Lento (Backward)
    (0.0, 0.0)                   # 4: Detenerse (Stop)
]
ACTION_SIZE = len(ACTIONS)
STATE_SIZE = NUM_SENSORS + 2 # Sensores IR (8) + (Distancia_a_meta, Ángulo_a_meta)

# Parámetros DQL
BUFFER_CAPACITY = 20000
GAMMA = 0.95 
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.9999
LEARNING_RATE = 0.0005
BATCH_SIZE = 64
UPDATE_TARGET_FREQ = 1000 
MAX_STEPS_PER_EPISODE = 2000
MODEL_FILENAME = "dql_epuck_checkpoint.pth" # Archivo para guardar/cargar
LOG_FILENAME = "rl_training_log.csv" # 🆕 Archivo para guardar las métricas

# --- 2. AYUDAS PARA WEBOTS Y LOGGING ---

def get_angle_to_goal(robot_orientation, vec_to_goal):
    """Calcula el ángulo relativo de la orientación del robot al vector de la meta."""
    robot_angle = math.atan2(robot_orientation[0], robot_orientation[2]) 
    goal_angle = math.atan2(vec_to_goal[0], vec_to_goal[2]) 
    angle_diff = goal_angle - robot_angle
    return math.atan2(math.sin(angle_diff), math.cos(angle_diff))

def check_boundary(robot_pos, limits):
    """Verifica si el robot está fuera de los límites XZ definidos."""
    x, y, z = robot_pos # Webots usa Y como el eje vertical, XZ como el plano de movimiento
    x_min, x_max, z_min, z_max = limits
    return not (x_min < x < x_max and z_min < z < z_max)

# 🆕 FUNCIÓN PARA INICIALIZAR EL ARCHIVO CSV
def setup_csv_logger(filename):
    """Crea o reinicia el archivo CSV con los encabezados."""
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Episode', 'Reward_Total', 'Steps', 'Epsilon', 'Success'])
    print(f"📄 Archivo CSV de log inicializado: {filename}")


# --- 3. ARQUITECTURA DEEP Q-NETWORK (DQN) ---
# ... (Clase DQN) ...
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.fc(x)

# --- 4. REPLAY BUFFER (MEMORIA DE EXPERIENCIAS) ---
# ... (Clase ReplayBuffer) ...
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        state = np.array(state, dtype=np.float32)
        next_state = np.array(next_state, dtype=np.float32)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        if len(self.buffer) < batch_size: return None
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        states = torch.FloatTensor(np.stack(state))
        actions = torch.LongTensor(action).unsqueeze(-1)
        rewards = torch.FloatTensor(reward)
        next_states = torch.FloatTensor(np.stack(next_state))
        dones = torch.BoolTensor(done)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# --- 5. AGENTE DEEP Q-LEARNING ---
# ... (Clase DQNAgent) ...
class DQNAgent:
    def __init__(self, model_path=None):
        self.state_size = STATE_SIZE
        self.action_size = ACTION_SIZE
        self.memory = ReplayBuffer(BUFFER_CAPACITY)
        self.gamma = GAMMA
        self.epsilon = EPSILON_START
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY
        self.steps_done = 0
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✅ Usando dispositivo de procesamiento: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"   - GPU: {torch.cuda.get_device_name(0)}")
        
        self.policy_net = DQN(self.state_size, self.action_size).to(self.device)
        self.target_net = DQN(self.state_size, self.action_size).to(self.device)
        
        # Lógica de carga
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            self.epsilon = self.epsilon_min 
        else:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            print("📦 Iniciando entrenamiento desde cero.")
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.criterion = nn.MSELoss()
        
        self.policy_net.train()

    def act(self, state):
        if self.policy_net.training and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_values = self.policy_net(state_tensor)
        return torch.argmax(action_values).item()

    def learn(self):
        if not self.policy_net.training or len(self.memory) < BATCH_SIZE: return
        
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)

        # Mover los tensores al dispositivo
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Cálculo de la Pérdida DQN
        current_q_values = self.policy_net(states).gather(1, actions).squeeze(-1)
        next_q_values = self.target_net(next_states).max(1)[0]
        target_q_values = rewards + (self.gamma * next_q_values * (~dones))

        loss = self.criterion(current_q_values, target_q_values.detach())
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
        self.steps_done += 1
        
        if self.steps_done % UPDATE_TARGET_FREQ == 0:
            self.update_target_net()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        print("--- Target Net Actualizada ---")
        self.save_model(MODEL_FILENAME)
        
    def save_model(self, filename):
        """Guarda los pesos de la Policy Network."""
        torch.save(self.policy_net.state_dict(), filename)
        print(f"📌 Modelo guardado en: {filename}")
        
    def load_model(self, filename):
        """Carga los pesos de un modelo guardado."""
        try:
            self.policy_net.load_state_dict(torch.load(filename, map_location=self.device))
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            print(f"✅ Modelo cargado exitosamente desde: {filename}")
        except Exception as e:
            print(f"❌ Error al cargar el modelo {filename}: {e}. Iniciando desde cero.")
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            
# --- 6. CONTROLADOR PRINCIPAL DE WEBOTS ---

# 🟢 CONFIGURACIÓN DEL MODO (True para Entrenamiento, False para Prueba)
TRAINING_MODE = False

def run_robot():
    # El Supervisor es requerido para manipular la posición
    robot = Supervisor() 
    timestep = int(robot.getBasicTimeStep())
    
    # 6.1. Inicialización de Dispositivos del e-puck
    ps = []
    for i in range(NUM_SENSORS):
        sensor_name = 'ps' + str(i)
        sensor = robot.getDevice(sensor_name)
        sensor.enable(timestep)
        ps.append(sensor)

    left_motor = robot.getDevice('left wheel motor')
    right_motor = robot.getDevice('right wheel motor')
    left_motor.setPosition(float('inf'))
    right_motor.setPosition(float('inf'))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    
    gps_device = robot.getDevice('gps')
    compass_device = robot.getDevice('compass')
    goal_node = robot.getFromDef("goal") 

    # --- VERIFICACIÓN DE DISPOSITIVOS Y META ---
    if gps_device is None or compass_device is None or goal_node is None:
        print("\n!! ERROR CRÍTICO: Dispositivo(s) o Meta no encontrado(s) !!")
        return

    gps_device.enable(timestep)
    compass_device.enable(timestep)

    # 6.2. Inicialización del Agente DQL
    agent = DQNAgent(model_path=MODEL_FILENAME)
    
    ## LÓGICA DE REINICIO DE POSICIÓN
    # Obtener el nodo del robot para manipular su posición
    robot_node = robot.getSelf()
    if robot_node is None:
        print("\n!! ERROR CRÍTICO: Nodo del robot (getSelf) no encontrado !!")
        return
        
    # Obtener los campos de traslación y rotación
    robot_translation_field = robot_node.getField("translation")
    robot_rotation_field = robot_node.getField("rotation")
    
    # Guardar la posición inicial (listas/tuplas)
    initial_position = robot_translation_field.getSFVec3f()
    initial_rotation = robot_rotation_field.getSFRotation()
    print(f"📌 Posición inicial guardada: {initial_position}")
    
    # 🆕 Inicializar el archivo de log CSV
    if TRAINING_MODE:
        setup_csv_logger(LOG_FILENAME)

    ## -----------------------------------------------------------
    
    if not TRAINING_MODE:
        agent.policy_net.eval()
        agent.epsilon = 0.0
        print("\n--- 🧪 MODO DE PRUEBA ACTIVADO (EPSILON=0.0) ---")
    else:
        agent.policy_net.train()
        print(f"\n--- 🧠 MODO DE ENTRENAMIENTO ACTIVADO (Epsilon Inicial: {agent.epsilon:.4f}) ---")

    episode = 0
    prev_state = None
    prev_action_index = None
    prev_distance_to_goal = None
    
    # 🆕 Variables de contador de episodio
    current_episode_reward = 0.0
    current_episode_steps = 0
    
    start_time = time.time()

    # 6.3. Bucle Principal de Simulación
    while robot.step(timestep) != -1:
        
        # --- Obtener el Estado Actual (s') ---
        ps_values = [sensor.getValue() for sensor in ps]
        ps_normalized = [v / 4096.0 for v in ps_values]

        goal_pos = np.array(goal_node.getPosition()) 
        robot_pos = np.array(gps_device.getValues()) # Posición actual [X, Y, Z]
        robot_orientation_vector = np.array(compass_device.getValues())
        
        vec_to_goal = goal_pos - robot_pos
        distance_to_goal = np.linalg.norm(vec_to_goal)
        angle_to_goal = get_angle_to_goal(robot_orientation_vector, vec_to_goal)
        
        current_state = np.array(ps_normalized + [distance_to_goal, angle_to_goal], dtype=np.float32)

        # 1. Ejecutar Acción
        action_index = agent.act(current_state)
        action_vel = ACTIONS[action_index]
        left_motor.setVelocity(action_vel[0])
        right_motor.setVelocity(action_vel[1])
        
        if prev_state is not None:
            
            # 2. Calcular Recompensa y Done
            reward = -0.05 # Penalización Base por Tiempo (Fomenta ruta corta)
            done = False
            
            # 🆕 ACUMULAR RECOMPENSA Y PASOS
            current_episode_reward += reward 
            current_episode_steps += 1

            # --- 🛑 VERIFICACIÓN DE SALIDA DE LÍMITES (Penalización) ---
            if check_boundary(robot_pos, WORLD_LIMITS):
                reward -= 50.0 # Gran penalización por salir del área
                done = True
                print(f"🚨 ¡Robot fuera del área de juego en el Episodio {episode + 1}!")
                
            # 1. EVITACIÓN DE OBSTÁCULOS (Penalización Fuerte)
            max_sensor_val = max(ps_values)
            if max_sensor_val > COLLISION_THRESHOLD: 
                # Penalización por COLISIÓN (Severa)
                reward -= 20.0 
                done = True # Terminar el episodio con una colisión grave
                print(f"❌ ¡Colisión detectada en el Episodio {episode + 1}!")
                
            if max_sensor_val > 400.0: 
                # Penalización por PROXIMIDAD (Gradual para evitación temprana)
                reward -= (max_sensor_val / 4096.0) * 5.0 

            # 2. PROGRESO HACIA EL OBJETIVO (Recompensa)
            if prev_distance_to_goal is not None:
                # Recompensa por Distancia Reducida (Progreso)
                delta_distance = prev_distance_to_goal - distance_to_goal
                reward += delta_distance * 10.0

                # Recompensa por Orientación Correcta (Eficiencia)
                angle_norm = 1.0 - (abs(angle_to_goal) / math.pi) 
                reward += angle_norm * 0.5 

            # 3. ÉXITO
            success_flag = 0 # 🆕 0=Fallo/Tiempo Límite, 1=Éxito
            if distance_to_goal < GOAL_DISTANCE_THRESHOLD:
                reward += 100.0 # Recompensa de éxito mucho más alta
                done = True
                success_flag = 1
                print(f"✅ ¡Meta Alcanzada en el Episodio {episode + 1}!")
            
            # 🆕 Acumular la recompensa final con la posible recompensa de éxito
            current_episode_reward += reward

            # 3. Almacenar Transición y Aprender
            if TRAINING_MODE:
                agent.memory.push(prev_state, prev_action_index, reward, current_state, done)
                agent.learn()
            
            # 4. Lógica de Fin de Episodio
            if done or (TRAINING_MODE and current_episode_steps >= MAX_STEPS_PER_EPISODE):
                episode += 1
                
                # Cálculo del tiempo y reinicio del contador
                elapsed_time = time.time() - start_time
                start_time = time.time() # Reiniciar el cronómetro para el siguiente episodio
                
                print(f"\n--- Fin del Episodio {episode} ---")
                
                # 🆕 📊 LOGGING DE DATOS AL CSV
                if TRAINING_MODE:
                    with open(LOG_FILENAME, 'a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow([
                            episode, 
                            f"{current_episode_reward:.2f}", # Recompensa total
                            current_episode_steps, 
                            f"{agent.epsilon:.4f}", 
                            success_flag
                        ])
                    
                    print(f"Pasos: {current_episode_steps}, Recompensa: {current_episode_reward:.2f}, Epsilon: {agent.epsilon:.4f}")
                
                print(f"Tiempo total transcurrido: {elapsed_time:.2f} segundos.")
                
                # 1. DETENER MOTORES INMEDIATAMENTE
                left_motor.setVelocity(0.0)
                right_motor.setVelocity(0.0)
                
                # 2. REINICIO DE POSICIÓN USANDO MANIPULACIÓN DE CAMPOS
                robot_translation_field.setSFVec3f(initial_position)
                robot_rotation_field.setSFRotation(initial_rotation)
                
                # 3. 🛠️ REINICIO DE LA FÍSICA para evitar la desintegración del robot
                robot.simulationResetPhysics()
                
                # 4. FORZAR UN PASO DE SIMULACIÓN PARA APLICAR EL CAMBIO FÍSICO
                if robot.step(timestep) == -1: break
                
                # 5. REINICIO LÓGICO
                prev_state = None
                prev_action_index = None
                prev_distance_to_goal = None
                
                # 🆕 REINICIO DE CONTADORES LOCALES PARA EL PRÓXIMO EPISODIO
                current_episode_reward = 0.0
                current_episode_steps = 0
                
                continue

        # 5. Guardar el estado actual como "prev" para el próximo paso
        prev_state = current_state
        prev_action_index = action_index
        prev_distance_to_goal = distance_to_goal

if __name__ == "__main__":
    try:
        run_robot()
    except Exception as e:
        print(f"Error en el controlador: {e}")