import tensorflow as tf
import numpy as np

# Генерируем случайные числа
x_train = np.random.randint(0, 100, (1000, 2))  # 1000 примеров, два числа в каждом
y_train = np.sum(x_train, axis=1)               # их суммы

# Преобразуем в float32 для TensorFlow
x_train = x_train.astype(np.float32)
y_train = y_train.astype(np.float32)


model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='relu', input_shape=(2,)),  # скрытый слой
    tf.keras.layers.Dense(1)  # выход — сумма
])


model.compile(optimizer='adam', loss='mean_squared_error')


model.fit(x_train, y_train, epochs=150, batch_size=32)
while True:
    a = float(input("Введите первое число: "))
    b = float(input("Введите второе число: "))

    x_test = np.array([[a, b]], dtype=np.float32)
    predicted_sum = model.predict(x_test)

    print("Сумма по модели:", predicted_sum[0][0])


