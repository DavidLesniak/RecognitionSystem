import tensorflow as tf

# Uproszczony wariant Grad-CAM++ (ważenie dodatnich gradientów czynnikiem alpha)
# dla modelu Sequential z warstwą Conv2D i końcową warstwą Dense.
def grad_cam(model, image_batch, conv_layer_index=None):
    if conv_layer_index is None:
        conv_layer_index = max(i for i, layer in enumerate(model.layers)
                               if isinstance(layer, tf.keras.layers.Conv2D))
    # Aktywacje ostatniej warstwy splotowej modelu Sequential V3
    features = tf.convert_to_tensor(image_batch)
    for layer in model.layers[:conv_layer_index + 1]:
        features = layer(features, training=False)

    with tf.GradientTape() as tape:
        tape.watch(features)
        hidden = features
        for layer in model.layers[conv_layer_index + 1:-1]:
            hidden = layer(hidden, training=False)

        # Wynik klasy przed Softmax pozwala obliczyć mapę także przy confidence bliskim 1.
        output_layer = model.layers[-1]
        hidden = tf.cast(hidden, output_layer.kernel.dtype)
        scores = tf.matmul(hidden, output_layer.kernel) + output_layer.bias
        probabilities = tf.nn.softmax(scores)
        class_index = tf.argmax(probabilities[0])
        class_score = tf.gather(scores[0], class_index)

    gradients = tf.cast(tape.gradient(class_score, features), tf.float32)
    features = tf.cast(features, tf.float32)
    positive_gradients = tf.nn.relu(gradients)
    feature_sum = tf.reduce_sum(features, axis=(1, 2), keepdims=True)
    alpha = 1.0 / (2.0 + feature_sum * positive_gradients)
    weights = tf.reduce_sum(
        alpha * positive_gradients, axis=(1, 2), keepdims=True
    )
    heatmap = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap)).numpy()
    predictions = probabilities[0].numpy()

    return int(class_index.numpy()), predictions, heatmap
