"""Управление светофором. Запуск: uv run --with numpy==2.0.2 python traffic_light.py"""
import numpy as np

# дороги в коде имеют номера 0 и 1
FLOW = (1.0, 0.5)  # сколько машин в среднем приезжает на каждую дорогу за такт
CAPACITY = 3  # сколько машин может проехать на зелёный за такт
HORIZON = 500  # сколько тактов длится один эпизод
LIMITS = (2, 5, 20)  # варианты предела видимости очереди
PERIOD = 1  # фиксированный светофор меняет фазу каждый такт
# число тестовых эпизодов и число эпизодов на одно обучение
TEST_EPISODES = 500
TRAIN_EPISODES = 1024
BATCH = 64  # сколько эпизодов обучения идёт одновременно
GAMMA = 0.95  # насколько учитываем будущую награду
TABLE_RATE = 0.05  # скорость обучения q-таблицы
NEURAL_RATE = 0.002  # скорость обучения сети в Adam
# отдельные начальные числа генератора для обучения и тестовых прибытий
TRAIN_SEED = 44
TEST_SEED = 43


def step(queue, green, arrivals):
    # сначала машины приезжают на обе дороги, потом проезжают на текущий зелёный
    updated = queue + arrivals
    # выбираем по одной очереди в каждом эпизоде, только на текущем зелёном
    rows = np.arange(len(green))
    updated[rows, green] = np.maximum(0, updated[rows, green] - CAPACITY)
    return updated


def observations(queue, green, limit):
    # из видимых очередей и номера дороги с зелёным получаем номер строки таблицы
    # ограничение видимости не меняет фактическую длину очереди
    visible = queue.clip(max=limit)
    return (visible[:, 0] * (limit + 1) + visible[:, 1]) * 2 + green


def matmul(left, right):
    # умножаем матрицы при расчёте выходов сети и градиентов
    return np.einsum("ij,jk->ik", left, right)


def update_table(table, states, actions, rewards, next_states, *,
                 gamma=GAMMA, learning_rate=TABLE_RATE):
    # в каждой строке две оценки: дать зелёный первой дороге или второй
    # цель для обновления — награда за такт плюс лучшая оценка следующего состояния
    expected = rewards + gamma * table[next_states].max(axis=1)
    errors = expected - table[states, actions]

    # если несколько эпизодов обновляют одну ячейку, берём среднюю ошибку
    cells = 2 * states + actions
    # для каждой затронутой ячейки считаем число попаданий и сумму ошибок
    counts = np.bincount(cells, minlength=table.size)
    totals = np.bincount(cells, weights=errors, minlength=table.size)
    table += learning_rate * (totals / np.maximum(1, counts)).reshape(table.shape)


def network_inputs(limit):
    # перебираем состояния в том же порядке, в котором их нумерует observations
    # делим две очереди на предел видимости, чтобы получить значения от 0 до 1
    return np.array([
        (first / limit, second / limit, green)
        for first in range(limit + 1)
        for second in range(limit + 1)
        for green in (0, 1)
    ])


def predict(inputs, parameters):
    hidden_weights, hidden_bias, output_weights, output_bias = parameters
    # ReLU заменяет отрицательные значения в скрытом слое нулями
    hidden = np.maximum(0, matmul(inputs, hidden_weights) + hidden_bias)
    # выходной слой даёт две оценки, по одной на каждую дорогу
    scores = matmul(hidden, output_weights) + output_bias
    return hidden, scores


class NeuralAgent:
    def __init__(self, limit, rng, *, gamma=GAMMA, learning_rate=NEURAL_RATE):
        self.inputs = network_inputs(limit)
        self.gamma = gamma
        self.learning_rate = learning_rate
        # три входа, 32 нейрона в скрытом слое и две оценки действий на выходе
        self.parameters = [
            rng.normal(0, 0.65, (3, 32)), np.full(32, 0.1),
            rng.normal(0, 0.15, (32, 2)), np.zeros(2),
        ]
        # копия весов задаёт цель для обучения и обновляется каждые 50 шагов
        self.target = [p.copy() for p in self.parameters]
        # Adam ведёт средние градиентов и их квадратов
        self.mean_gradient = [np.zeros_like(p) for p in self.parameters]
        self.mean_square = [np.zeros_like(p) for p in self.parameters]
        self.updates = 0

    def learn(self, states, hidden, scores, actions, rewards, next_states):
        # копия сети помогает оценить, чего ждать на следующем такте
        _, future = predict(self.inputs[next_states], self.target)
        expected = rewards + self.gamma * future.max(axis=1)

        # исправляем оценку выбранного действия, ограничивая влияние больших ошибок
        rows = np.arange(len(actions))
        errors = scores[rows, actions] - expected
        output_gradient = np.zeros_like(scores)
        output_gradient[rows, actions] = np.clip(errors, -1, 1) / len(actions)
        # передаём ошибку от выходного слоя к скрытому через активные нейроны ReLU
        hidden_gradient = matmul(output_gradient, self.parameters[2].T) * (hidden > 0)
        gradients = [
            matmul(self.inputs[states].T, hidden_gradient), hidden_gradient.sum(axis=0),
            matmul(hidden.T, output_gradient), output_gradient.sum(axis=0),
        ]
        self.apply_adam(gradients)
        if self.updates % 50 == 0:
            self.target = [p.copy() for p in self.parameters]

    def apply_adam(self, gradients):
        # алгоритм Adam учитывает направление и размер прошлых поправок
        self.updates += 1
        for i, gradient in enumerate(gradients):
            self.mean_gradient[i] = 0.9 * self.mean_gradient[i] + 0.1 * gradient
            self.mean_square[i] = 0.999 * self.mean_square[i] + 0.001 * gradient ** 2
            # компенсируем то, что средние в начале обучения заполнены нулями
            average = self.mean_gradient[i] / (1 - 0.9 ** self.updates)
            square = self.mean_square[i] / (1 - 0.999 ** self.updates)
            self.parameters[i] -= self.learning_rate * average / (np.sqrt(square) + 1e-8)


def choose_actions(scores, epsilon, rng):
    # иногда пробуем случайную дорогу, чтобы проверить другой вариант
    explore = rng.random(len(scores)) < epsilon
    random_roads = rng.integers(2, size=len(scores))
    return np.where(explore, random_roads, scores.argmax(axis=1))


def train(limit, neural, seed, *, gamma=GAMMA, batch=BATCH, learning_rate=None,
          on_batch_end=None, checkpoint_path=None):
    if batch < 1:
        raise ValueError("batch должен быть положительным")
    if checkpoint_path is not None and not neural:
        raise ValueError("чекпойнт содержит веса нейросети")
    if learning_rate is None:
        learning_rate = NEURAL_RATE if neural else TABLE_RATE

    # отдельные генераторы для выбора действий, потока машин и начальных весов
    streams = np.random.SeedSequence(seed).spawn(3)
    action_rng, traffic_rng, weight_rng = [np.random.default_rng(s) for s in streams]
    if neural:
        network = NeuralAgent(limit, weight_rng, gamma=gamma, learning_rate=learning_rate)
    else:
        # две очереди от 0 до limit и два варианта текущего зелёного
        state_count = 2 * (limit + 1) ** 2
        table = np.zeros((state_count, 2))

    # для скорости моделируем несколько независимых перекрёстков одновременно
    for episode in range(0, TRAIN_EPISODES, batch):
        # последняя группа может быть меньше, чтобы соблюсти число эпизодов
        batch_size = min(batch, TRAIN_EPISODES - episode)
        queue = np.zeros((batch_size, 2), dtype=int)
        green = np.zeros(batch_size, dtype=int)
        # снижаем вероятность случайного выбора до 8%
        epsilon = max(0.08, 1 - episode / (0.8 * TRAIN_EPISODES))
        for _ in range(HORIZON):
            # получаем две оценки для выбора дороги на следующем такте
            states = observations(queue, green, limit)
            if neural:
                hidden, scores = predict(network.inputs[states], network.parameters)
            else:
                scores = table[states]
            actions = choose_actions(scores, epsilon, action_rng)

            # машины едут по текущему сигналу, выбранный включится на следующем такте
            arrivals = traffic_rng.poisson(FLOW, (batch_size, 2))
            queue = step(queue, green, arrivals)
            green = actions
            next_states = observations(queue, green, limit)
            # штраф равен числу машин в обеих очередях после проезда
            rewards = -queue.sum(axis=1)
            if neural:
                network.learn(states, hidden, scores, actions, rewards, next_states)
            else:
                update_table(table, states, actions, rewards, next_states,
                             gamma=gamma, learning_rate=learning_rate)

        if on_batch_end is not None:
            # проверяем текущую политику после группы эпизодов
            scores = predict(network.inputs, network.parameters)[1] if neural else table
            on_batch_end(episode + batch_size, scores.argmax(axis=1))

    # для каждого состояния оставляем дорогу с наибольшей оценкой
    if neural:
        if checkpoint_path is not None:
            # сохраняем веса обеих полносвязных матриц и их смещения
            np.savez_compressed(checkpoint_path, qmax=limit,
                                hidden_weights=network.parameters[0], hidden_bias=network.parameters[1],
                                output_weights=network.parameters[2], output_bias=network.parameters[3])
        _, table = predict(network.inputs, network.parameters)
    return table.argmax(axis=1)


def load_neural_checkpoint(path):
    # восстанавливаем политику из сохраненных весов без повторного обучения
    with np.load(path, allow_pickle=False) as checkpoint:
        limit = int(checkpoint["qmax"].item())
        weights = [checkpoint[key] for key in
                   ("hidden_weights", "hidden_bias", "output_weights", "output_bias")]
    _, scores = predict(network_inputs(limit), weights)
    return limit, scores.argmax(axis=1)


def mean_wait_for_departed(arrivals, final_queue, queue_area):
    # каждая машина в очереди добавляет один такт к общему ожиданию
    # машины едут по порядку: в конце вычитаем ожидание последних, ещё не проехавших
    departed = arrivals.sum(axis=0) - final_queue
    arrived_so_far = arrivals.cumsum(axis=0)
    # считаем, сколько тактов в сумме ждали машины, которые остались к концу эпизода
    unfinished_wait = np.maximum(0, arrived_so_far - departed).sum()
    return (queue_area.sum() - unfinished_wait) / departed.sum()


def max_red_for_flow(flow, capacity):
    # при расчёте предела оставляем запас на случайные всплески прибытий
    # берём 80% пропускной способности для запаса и вычитаем один такт зелёного
    return tuple(max(1, int(0.8 * capacity / rate) - 1) for rate in flow)


def evaluate(policy, limit, arrivals, *, max_red=None):
    # каждый тестовый эпизод начинается с пустых очередей и зелёного на первой дороге
    ticks, episodes, _ = arrivals.shape
    queue = np.zeros((episodes, 2), dtype=int)
    green = np.zeros(episodes, dtype=int)
    queue_area = np.zeros(episodes, dtype=int)
    if max_red is not None:
        # одно число действует на обе дороги, пара задаёт отдельный предел для каждой
        red_limits = np.broadcast_to(max_red, (2,))
        red_ticks = np.zeros(episodes, dtype=int)
    for t, incoming in enumerate(arrivals):
        # таймер выбирает сигнал по расписанию, обученный агент — по номеру состояния
        if policy is None:
            action = np.full(episodes, ((t + 1) // PERIOD) % 2)
        else:
            action = policy[observations(queue, green, limit)]
        if max_red is not None:
            # учитываем текущий красный и при необходимости переключаем следующий сигнал
            red_ticks += 1
            red_road = 1 - green
            action = np.where(red_ticks >= red_limits[red_road], red_road, action)
            # после переключения у дороги с новым красным начинается новый отсчёт
            red_ticks[action != green] = 0
        queue = step(queue, green, incoming)
        green = action
        # суммируем очереди после каждого такта, отдельно для каждого эпизода
        queue_area += queue.sum(axis=1)

    # получаем среднюю очередь за такт и среднее ожидание среди проехавших
    mean_queue = queue_area.mean() / ticks
    mean_wait = mean_wait_for_departed(arrivals, queue, queue_area)
    return mean_queue, mean_wait


def main():
    # один набор тестовых потоков для всех светофоров
    arrivals = np.random.default_rng(TEST_SEED).poisson(FLOW, (HORIZON, TEST_EPISODES, 2))
    queue, wait = evaluate(None, LIMITS[0], arrivals)
    print("Qmax  Светофор       Очередь, машин    Ожидание, тактов")
    print(f" все  Таймер         {queue:.3f}             {wait:.3f}", flush=True)
    # ограничение красного применяется при проверке нейросети
    max_red = max_red_for_flow(FLOW, CAPACITY)
    for limit in LIMITS:
        for name, neural in [('Таблица', False), ('Нейросеть', True)]:
            policy = train(limit, neural, TRAIN_SEED)
            queue, wait = evaluate(policy, limit, arrivals, max_red=max_red if neural else None)
            print(f"{limit:4}  {name:10}     {queue:.3f}             {wait:.3f}", flush=True)


if __name__ == '__main__':
    main()
