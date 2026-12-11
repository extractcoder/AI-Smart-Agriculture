
"""Optional CNN training. Requires TensorFlow and a labelled image-folder dataset."""
import argparse, json
from pathlib import Path
import tensorflow as tf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Folder with one subfolder per class")
    args = parser.parse_args()
    data_dir = Path(args.data)
    train = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="training", seed=42,
        image_size=(224,224), batch_size=32)
    val = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="validation", seed=42,
        image_size=(224,224), batch_size=32)
    labels = train.class_names
    autotune = tf.data.AUTOTUNE
    train = train.map(lambda x,y: (tf.cast(x,tf.float32)/255.0,y)).prefetch(autotune)
    val = val.map(lambda x,y: (tf.cast(x,tf.float32)/255.0,y)).prefetch(autotune)
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"),
                               tf.keras.layers.RandomRotation(0.08),
                               tf.keras.layers.RandomZoom(0.1)])
    base = tf.keras.applications.MobileNetV2(input_shape=(224,224,3),
        include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((224,224,3))
    x = aug(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x*255.0)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=8)
    root = Path(__file__).resolve().parents[1]
    (root/"models").mkdir(exist_ok=True)
    model.save(root/"models"/"disease_model.keras")
    (root/"models"/"disease_labels.json").write_text(json.dumps(labels,indent=2),encoding="utf-8")
    print("Saved disease model and labels. Evaluate on independent field images before use.")

if __name__ == "__main__":
    main()
